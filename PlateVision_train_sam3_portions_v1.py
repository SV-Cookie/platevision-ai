"""PlateVision: train a DEVELOPMENT portion model on actual SAM 3 mask features.

Run from ~/platevision-sam3, with FastAPI stopped:

    python PlateVision_train_sam3_portions_v1.py --train-dishes 30 --val-dishes 12 --max-foods-per-dish 2

Then, if the pilot succeeds, run with the full development split:

    python PlateVision_train_sam3_portions_v1.py --train-dishes 0 --val-dishes 0 --max-foods-per-dish 0

0 means no cap. Inference is cached incrementally and can resume after interruption.

Important limitations:
- Ground-truth ingredient names are provided as SAM 3 prompts; Gemini recognition is not evaluated.
- Food masses reflect standardized NutritionVerse portions, NOT general food-weight accuracy.
- No TEST split is used. The model is not saved as live/production-ready.
- Missing SAM 3 detections are reported separately, never counted as 0 g.
- SAM 3 is run once per image–food-category, with one image per dish-category.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, median_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from backend.segmentation import get_sam_processor
from PlateVision_pilot_sam3_counts import make_prompt
from PlateVision_visualize_sam3_vs_coco import masks_from_output

DATA = Path("dataset/processed/nutritionverse_ingredient_mask_features.csv")
OUTPUT_DIR = Path("outputs/ingredient_portion_experiment/sam3_training_v1")
CACHE = OUTPUT_DIR / "sam3_feature_cache.csv"
NUMERIC = ["mask_instance_count", "mask_area_ratio", "largest_mask_area_ratio", "bbox_area_sum_ratio"]
GEOMETRY = NUMERIC[1:]
SEED = 42


def select_cases(frame: pd.DataFrame, dish_cap: int, foods_per_dish: int) -> pd.DataFrame:
    # Use one deterministic photo for each dish-category; never duplicate the target.
    cases = (frame.sort_values(["dish_id", "food_name", "file_name"])
             .drop_duplicates(["dish_id", "food_name"]).copy())
    dish_ids = np.array(sorted(cases["dish_id"].unique()))
    rng = np.random.default_rng(SEED)
    rng.shuffle(dish_ids)
    if dish_cap:
        dish_ids = dish_ids[:dish_cap]
    cases = cases.loc[cases["dish_id"].isin(dish_ids)].copy()
    # Shuffle food categories within each selected dish to avoid alphabetical sampling bias.
    if foods_per_dish:
        cases["order"] = rng.random(len(cases))
        cases = (cases.sort_values(["dish_id", "order"])
                 .groupby("dish_id", group_keys=False).head(foods_per_dish))
        cases = cases.drop(columns="order")
    return cases.sort_values(["dish_id", "food_name"]).reset_index(drop=True)


def extract_sam_features(masks: list[np.ndarray], width: int, height: int) -> dict:
    image_area = width * height
    areas = []
    total_bbox_area = 0
    for mask in masks:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (height, width):
            raise ValueError(f"Incorrect mask size: {mask.shape}; expected {(height, width)}")
        area = int(mask.sum())
        if area <= 0:
            continue
        yy, xx = np.where(mask)
        total_bbox_area += int(xx.max() - xx.min() + 1) * int(yy.max() - yy.min() + 1)
        areas.append(area)
    return {
        "mask_instance_count": len(areas),
        "mask_area_ratio": sum(areas) / image_area,
        "largest_mask_area_ratio": (max(areas) / image_area) if areas else 0.0,
        "bbox_area_sum_ratio": total_bbox_area / image_area,
    }


def create_model(numeric: list[str]) -> Pipeline:
    return Pipeline([
        ("preprocess", ColumnTransformer([
            ("number", SimpleImputer(strategy="median"), numeric),
            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["food_name"]),
        ])),
        ("estimator", ExtraTreesRegressor(
            n_estimators=180, min_samples_leaf=2, max_features=0.9,
            n_jobs=-1, random_state=SEED,
        )),
    ])


def persist_cache(rows: dict[tuple[str, str], dict]) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    temp = CACHE.with_suffix(".tmp.csv")
    pd.DataFrame(list(rows.values())).to_csv(temp, index=False)
    temp.replace(CACHE)


def load_cache() -> dict[tuple[str, str], dict]:
    if not CACHE.is_file():
        return {}
    frame = pd.read_csv(CACHE, keep_default_na=False)
    if not {"image_path", "food_name", "status"}.issubset(frame.columns):
        raise ValueError("SAM feature cache is invalid; don't reuse until inspected")
    return {
        (str(row["image_path"]), str(row["food_name"])): row.to_dict()
        for _, row in frame.iterrows()
    }


def get_features(cases: pd.DataFrame) -> pd.DataFrame:
    cache = load_cache()
    pending = []
    for _, r in cases.iterrows():
        key = (str(r.image_path), str(r.food_name))
        if key not in cache or cache[key].get("status") == "error":
            pending.append(r)
    print(f"SAM 3 image-category cases requested: {len(cases)}; cached: {len(cases)-len(pending)}; to run: {len(pending)}", flush=True)
    if pending:
        print("Loading SAM 3. Keep FastAPI stopped during this experiment.", flush=True)
        processor = get_sam_processor()
        for i, r in enumerate(pending, 1):
            path = Path(str(r.image_path))
            category = str(r.food_name)
            prompt = "ribs" if category == "rib" else make_prompt(category)
            entry: dict = {"image_path": str(path), "food_name": category, "prompt": prompt}
            try:
                if not path.is_file():
                    raise FileNotFoundError(str(path))
                with Image.open(path) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                # Autocast is needed in this project's SAM 3 setup to avoid BF16/float32 mismatch.
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    state = processor.set_image(image)
                    result = processor.set_text_prompt(state=state, prompt=prompt)
                masks = masks_from_output(result, image.width, image.height)
                features = extract_sam_features(masks, image.width, image.height)
                entry.update(features)
                entry["status"] = "detected" if features["mask_instance_count"] else "no_mask"
                del state, result, masks
            except Exception as exc:
                entry.update(status="error", error=f"{type(exc).__name__}: {exc}")
            cache[(str(path), category)] = entry
            # Save each result so a GPU reset or Ctrl+C doesn't discard previous work.
            persist_cache(cache)
            print(f"  [{i}/{len(pending)}] {category:30s} {entry['status']}", flush=True)
    cached_data = pd.DataFrame([
        cache[(str(r.image_path), str(r.food_name))]
        for _, r in cases.iterrows()
    ])
    # Join on both image path and category. The original sample's label and split are authoritative.
    # Keep reference COCO features for inspection, but models must see ONLY SAM 3 features.
    reference = cases.rename(columns={name: f"coco_{name}" for name in NUMERIC})
    merged = reference.merge(cached_data, how="left", on=["image_path", "food_name"], validate="one_to_one")
    for name in NUMERIC:
        merged[name] = pd.to_numeric(merged[name], errors="coerce")
    return merged


def metrics(y, pred) -> dict:
    return {
        "n": len(y),
        "mae_g": round(float(mean_absolute_error(y, pred)), 3),
        "medae_g": round(float(median_absolute_error(y, pred)), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-dishes", type=int, default=30, help="0 for all training dishes")
    ap.add_argument("--val-dishes", type=int, default=12, help="0 for all validation dishes")
    ap.add_argument("--max-foods-per-dish", type=int, default=2, help="0 for all food categories")
    args = ap.parse_args()
    if min(args.train_dishes, args.val_dishes, args.max_foods_per_dish) < 0:
        ap.error("Caps must be >= 0 (0 = all)")
    if not DATA.is_file():
        raise SystemExit(f"Missing {DATA}; run mask-feature preparation first")
    source = pd.read_csv(DATA)
    required = {"dish_id", "split", "image_path", "file_name", "food_name", "weight_g", *NUMERIC}
    if not required.issubset(source.columns):
        raise SystemExit(f"Missing feature columns: {sorted(required-source.columns)}")
    source["split"] = source["split"].astype(str).str.lower().str.strip()
    if (source.groupby("dish_id")["split"].nunique() > 1).any():
        raise SystemExit("Dish leakage across original splits")
    train = select_cases(source.loc[source.split.eq("train")], args.train_dishes, args.max_foods_per_dish)
    val = select_cases(source.loc[source.split.eq("val")], args.val_dishes, args.max_foods_per_dish)
    if train.empty or val.empty:
        raise SystemExit("Selected empty train or validation data")
    print("\n=== SAM 3 TRAINING FEATURES | DEVELOPMENT EXPERIMENT ===")
    print(f"TRAIN: {train.dish_id.nunique()} dishes; {len(train)} category targets")
    print(f"VAL: {val.dish_id.nunique()} dishes; {len(val)} category targets")
    print("Using true food categories as prompts, NOT Gemini labels.")
    selected = pd.concat([train, val], ignore_index=True)
    sam = get_features(selected)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sam.to_csv(OUTPUT_DIR / "requested_cases_with_sam_features.csv", index=False)
    for name in ("train", "val"):
        frame = sam.loc[sam.split.eq(name)]
        print(f"{name}: attempted={len(frame)}, detected={int(frame.status.eq('detected').sum())}, "
              f"no_mask={int(frame.status.eq('no_mask').sum())}, error={int(frame.status.eq('error').sum())}")
    usable_train = sam.loc[sam.split.eq("train") & sam.status.eq("detected")].copy()
    usable_val = sam.loc[sam.split.eq("val") & sam.status.eq("detected")].copy()
    if len(usable_train) < 5 or len(usable_val) < 2:
        raise SystemExit("Not enough SAM 3 detections for modeling; results cached. Increase sample caps.")
    # Train only on automatically generated masks; this removes the COCO->SAM feature-source shift.
    # No-mask observations are abstentions, NOT 0-gram training targets.
    # Category median is learned only from TRAIN dishes with valid measured weights, irrespective of mask detection.
    train_medians = (train.groupby(["dish_id", "food_name"], as_index=False)
                     .first().groupby("food_name")["weight_g"].median().to_dict())
    global_median = float(train["weight_g"].median())
    usable_val["category_median_g"] = usable_val["food_name"].map(train_medians).fillna(global_median)
    for key, numeric in [("count_and_geometry", NUMERIC), ("geometry_only", GEOMETRY)]:
        model = create_model(numeric)
        features = ["food_name", *numeric]
        model.fit(usable_train[features], usable_train["weight_g"].astype(float))
        usable_val[f"{key}_g"] = model.predict(usable_val[features])
        # Development-only artifact; no code in FastAPI imports or uses it.
        joblib.dump({"model": model, "features": features, "model_name": key,
                     "mask_source": "SAM3", "live_ready": False,
                     "notes": "Development validation only. TRUE category prompts and standardized portions."},
                    OUTPUT_DIR / f"{key}_development.joblib")
    print("\n=== SAM 3 TRAINED -> SAM 3 VALIDATION (DEVELOPMENT ONLY) ===")
    print(f"Detected validation coverage: {len(usable_val)}/{len(val)} "
          f"({100*len(usable_val)/len(val):.1f}%)")
    for key in ("category_median", "count_and_geometry", "geometry_only"):
        m = metrics(usable_val["weight_g"], usable_val[f"{key}_g"])
        print(f"{key:20s} MAE {m['mae_g']:7.2f} g | MedAE {m['medae_g']:7.2f} g | n={m['n']}")
    usable_val["abs_error_full_g"] = (usable_val["weight_g"] - usable_val["count_and_geometry_g"]).abs()
    print("\nWorst detected validation examples:")
    print(usable_val.sort_values("abs_error_full_g", ascending=False)[
        ["dish_id", "food_name", "weight_g", "mask_instance_count", "count_and_geometry_g", "abs_error_full_g"]
    ].head(8).round(1).to_string(index=False))
    usable_val.to_csv(OUTPUT_DIR / "validation_predictions_detected.csv", index=False)
    meta = {"created_utc": datetime.now(timezone.utc).isoformat(),
            "train_dishes": int(train.dish_id.nunique()), "val_dishes": int(val.dish_id.nunique()),
            "attempted_val": len(val), "detected_val": len(usable_val),
            "note": "No-mask rate not included in conditional MAE; not live accuracy; test untouched."}
    (OUTPUT_DIR / "run_summary.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSaved incremental features and results in {OUTPUT_DIR}")
    print("Do NOT deploy these models yet; review transfer on unseen images and recognition errors.")


if __name__ == "__main__":
    main()
