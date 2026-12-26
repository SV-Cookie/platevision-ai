"""Experimental total-dish weight prediction endpoint for PlateVision.

Copy to backend/weight_estimation.py, then in backend/main.py add:
    from backend.weight_estimation import router as weight_router
    app.include_router(weight_router)

This module deliberately reuses batch_sam3_features.extract_features, because the
saved model was trained on that exact feature definition (generic "food" masks,
optional plate geometry). The Gemini-label-specific masks shown in the dashboard
are NOT interchangeable with those training features.
"""

import logging
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from backend.segmentation import SAM_LOCK, get_sam_processor
from batch_sam3_features import extract_features as extract_training_sam3_features

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["weight estimation"])
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "sam3_best_validation_model.joblib"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
ALLOWED_TYPES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}


@lru_cache(maxsize=1)
def load_weight_model() -> dict:
    """Load only the locally trained, trusted model bundle."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")
    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or not {"model", "features"} <= bundle.keys():
        raise ValueError("Model bundle must contain 'model' and 'features'.")
    if not bundle["features"]:
        raise ValueError("Saved feature list is empty.")
    return bundle


def extract_rgb_features(path: Path) -> dict[str, float]:
    """Match the RGB calculations used by train_sam3_ablation.py exactly."""
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        image.thumbnail((256, 256))
        pixels = np.asarray(image, dtype=np.float32) / 255.0

    maximum = pixels.max(axis=2)
    minimum = pixels.min(axis=2)
    saturation = (maximum - minimum) / np.maximum(maximum, 1e-6)
    brightness = pixels.mean(axis=2)
    height, width = brightness.shape
    center = np.s_[height // 4:3 * height // 4, width // 4:3 * width // 4]

    features = {}
    for channel, color in enumerate(("red", "green", "blue")):
        features[f"{color}_mean"] = float(pixels[:, :, channel].mean())
        features[f"{color}_std"] = float(pixels[:, :, channel].std())

    features["brightness_mean"] = float(brightness.mean())
    features["brightness_std"] = float(brightness.std())
    features["saturation_mean"] = float(saturation.mean())
    features["saturation_std"] = float(saturation.std())
    features["saturated_fraction"] = float((saturation > 0.25).mean())
    features["bright_fraction"] = float((brightness > 0.9).mean())
    features["center_saturation"] = float(saturation[center].mean())
    features["center_nonwhite_fraction"] = float(
        ((brightness[center] < 0.9) | (saturation[center] > 0.2)).mean()
    )
    features["horizontal_edges"] = float(
        (np.abs(np.diff(brightness, axis=1)) > 0.1).mean()
    )
    features["vertical_edges"] = float(
        (np.abs(np.diff(brightness, axis=0)) > 0.1).mean()
    )
    return features


def estimate_dish_weight(image_bytes: bytes, suffix: str) -> dict:
    """Run the exact training-time feature extractor on an uploaded image."""
    bundle = load_weight_model()

    # The historical feature extractor accepts an image path. A temporary file
    # preserves the original image dimensions and EXIF information, which are
    # part of the trained feature pipeline.
    with TemporaryDirectory(prefix="platevision-weight-") as folder:
        image_path = Path(folder) / f"meal{suffix}"
        image_path.write_bytes(image_bytes)

        rgb_features = extract_rgb_features(image_path)

        # Share the cached model and lock with /api/segment. Do not create a
        # second SAM 3 model or overlap processor state across requests.
        with SAM_LOCK:
            processor = get_sam_processor()
            sam_features, _, _, _ = extract_training_sam3_features(
                processor, image_path
            )

    features = {**rgb_features, **sam_features}
    feature_names = list(bundle["features"])
    missing = [name for name in feature_names if name not in features]
    if missing:
        raise ValueError(f"Required training-time features are missing: {missing}")

    ordered = pd.DataFrame(
        [{name: features[name] for name in feature_names}],
        columns=feature_names,
    )
    for name in feature_names:
        ordered[name] = pd.to_numeric(ordered[name], errors="coerce")

    # ==========================================
    # OUT-OF-DISTRIBUTION DETECTION
    # ==========================================

    bright_fraction = rgb_features["bright_fraction"]

    # Provisional threshold based on the observed
    # maximum of 0.1099 in our 157 training images.
    # A small margin is allowed.
    brightness_limit = 0.12

    if bright_fraction > brightness_limit:

        logger.warning(
            "Image outside training brightness range: %.4f",
            bright_fraction
        )

        return {
            "status": "manual_weight_required",
            "prediction_type": "total_dish_weight",
            "predicted_weight_g": None,
            "model": bundle.get(
                "experiment",
                "saved_validation_model"
            ),
            "bright_fraction": round(bright_fraction, 4),
            "reason": (
                "Image brightness is outside the observed "
                "training range. Automatic weight estimation "
                "is unavailable for this photograph."
            ),
            "manual_entry_required": True
        }

    # Obtain the raw regression prediction
    predicted = float(bundle["model"].predict(ordered)[0])

    # ==========================================
    # DEBUG: RIDGE FEATURE CONTRIBUTIONS
    # ==========================================

    pipeline = bundle["model"]

    # Transform input features exactly as during training.
    transformed = pipeline[:-1].transform(ordered)

    # Retrieve Ridge regression coefficients.
    ridge = pipeline.named_steps["regressor"]

    coefficients = ridge.coef_.ravel()

    # Retrieve feature names, including any
    # missing-value indicators.
    feature_labels = (
        pipeline.named_steps["imputer"]
        .get_feature_names_out(feature_names)
    )

    # Calculate each feature's contribution.
    contributions = transformed[0] * coefficients

    feature_contributions = sorted(
        zip(feature_labels, contributions),
        key=lambda item: item[1]
    )

    print("\n=== RIDGE MODEL CONTRIBUTIONS ===")

    print("Model intercept:", round(float(ridge.intercept_), 2))

    print("\nLargest negative contributions:")

    for name, value in feature_contributions[:10]:
        print(f"{name}: {value:.2f} g")

    print("\nLargest positive contributions:")

    for name, value in feature_contributions[-5:]:
        print(f"{name}: {value:.2f} g")

    print("=================================\n")

    # Debug: inspect the model output and features
    print("\n========== WEIGHT MODEL DEBUG ==========")
    print(f"Raw predicted weight: {predicted:.3f} g")

    print("Food detected:", sam_features["food_detected"])
    print("Plate detected:", sam_features["plate_detected"])

    print("Food area ratio:", sam_features["food_area_ratio"])
    print("Plate area ratio:", sam_features["plate_area_ratio"])
    print("Food-to-plate ratio:", sam_features["food_plate_ratio"])

    print("========================================\n")

    # Reject invalid numerical predictions
    if not np.isfinite(predicted):
        raise ValueError(
            f"Model produced a non-finite prediction: {predicted}"
        )

    # Negative or zero mass is physically impossible
    if predicted <= 0:
        raise ValueError(
            f"Model predicted {predicted:.2f} g. "
            "This is not a physically valid food weight."
        )

    return {
        "status": "success",
        "prediction_type": "total_dish_weight",
        "predicted_weight_g": round(predicted, 1),
        "model": bundle.get("experiment", "saved_validation_model"),
        "food_detected": bool(sam_features["food_detected"]),
        "plate_candidate_detected": bool(sam_features["plate_detected"]),
        "food_area_ratio": sam_features["food_area_ratio"],
        "food_plate_ratio": (
            None if pd.isna(sam_features["food_plate_ratio"])
            else round(float(sam_features["food_plate_ratio"]), 5)
        ),
        "note": (
            "Experimental prediction of TOTAL dish weight, not grams per ingredient. "
            "Reference held-out MAE: 156.90 g on 34 NutritionVerse dishes; "
            "accuracy for user uploads is not established."
        ),
    }


@router.post("/weight")
async def predict_weight(file: UploadFile = File(...)):
    suffix = ALLOWED_TYPES.get(file.content_type)
    if not suffix:
        raise HTTPException(status_code=415, detail="Use a JPG, PNG, or WebP image.")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB.")

    try:
        with Image.open(BytesIO(data)) as source:
            if source.width * source.height > MAX_PIXELS:
                raise HTTPException(status_code=413, detail="Image resolution is too large.")
            source.verify()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image.") from exc

    try:
        return await run_in_threadpool(estimate_dish_weight, data, suffix)
    except (FileNotFoundError, ValueError) as exc:
        logger.exception("Weight prediction configuration or feature error")
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Weight prediction failed")
        raise HTTPException(status_code=500, detail="Weight inference failed; inspect backend logs.") from exc
