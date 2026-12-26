
import argparse
import csv
import hashlib
import math

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from PIL import Image, ImageOps

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(__file__).resolve().parent

MANIFEST = (
    BASE / "dataset/processed/nutritionverse_manifest.csv"
)

OUTPUT = BASE / "dataset/processed/sam3_features.csv"

PREVIEW_DIR = (
    BASE / "dataset/processed/sam3_previews"
)

PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "image_path",
    "dish_id",
    "split",
    "actual_weight_g",
    "food_detected",
    "food_instances",
    "food_area_ratio",
    "food_bbox_ratio",
    "food_width_ratio",
    "food_height_ratio",
    "food_r_mean",
    "food_g_mean",
    "food_b_mean",
    "plate_detected",
    "plate_area_ratio",
    "food_plate_ratio",
]


# ==========================================
# SAM 3 MASK EXTRACTION
# ==========================================

def predict_masks(processor, state, prompt, shape):

    processor.reset_all_prompts(state)

    result = processor.set_text_prompt(
        state=state,
        prompt=prompt
    )

    masks = []

    for tensor in result["masks"]:

        mask = (
            tensor.detach()
            .float()
            .cpu()
            .numpy()
            .squeeze() > 0.5
        )

        if mask.shape != shape:
            continue

        masks.append(mask)

    return masks


# ==========================================
# AUTOMATIC PLATE FITTING
# ==========================================

def find_plate(processor, state, height, width):

    best_score = float("-inf")
    best_ellipse = None
    best_mask = None

    prompts = [
        "dinner plate",
        "round white plate",
        "ceramic plate"
    ]

    for prompt in prompts:

        masks = predict_masks(
            processor, state, prompt, (height, width)
        )

        for mask in masks:

            fraction = float(mask.mean())

            if not 0.06 < fraction < 0.90:
                continue

            binary = mask.astype(np.uint8) * 255

            contours, _ = cv2.findContours(
                binary,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            if not contours:
                continue

            contour = max(
                contours,
                key=cv2.contourArea
            )

            hull = cv2.convexHull(contour)

            points = (
                hull if len(hull) >= 5
                else contour
            )

            if len(points) < 5:
                continue

            ellipse = cv2.fitEllipse(points)

            (cx, cy), (a, b), angle = ellipse

            if min(a, b) <= 0:
                continue

            aspect = max(a, b) / min(a, b)

            estimated_area = math.pi * a * b / 4

            area_ratio = estimated_area / (width * height)

            center_distance = math.hypot(
                cx - width / 2,
                cy - height / 2
            ) / min(width, height)

            if not (
                0.10 < area_ratio < 0.85
                and aspect < 1.60
                and center_distance < 0.35
            ):
                continue

            plate_mask = np.zeros(
                (height, width),
                dtype=np.uint8
            )

            cv2.ellipse(
                plate_mask,
                ellipse,
                1,
                thickness=-1
            )

            # Reject ellipses substantially cut
            # off by the image boundaries.
            visible_fraction = (
                np.count_nonzero(plate_mask)
                / estimated_area
            )

            if visible_fraction < 0.90:
                continue

            score = (
                area_ratio
                - 0.30 * center_distance
                - 0.25 * (aspect - 1)
            )

            if score > best_score:
                best_score = score
                best_ellipse = ellipse
                best_mask = plate_mask.astype(bool)

    return best_ellipse, best_mask


# ==========================================
# EXTRACT IMAGE FEATURES
# ==========================================

def extract_features(processor, image_path):

    with Image.open(image_path) as original:
        image = ImageOps.exif_transpose(
            original
        ).convert("RGB")

    rgb = np.asarray(image)

    height, width = rgb.shape[:2]

    # Reuse one image encoding for all prompts.
    with torch.inference_mode():
        with torch.autocast(
            "cuda",
            dtype=torch.bfloat16
        ):

            state = processor.set_image(image)

            # Generic food segmentation.
            food_masks = predict_masks(
                processor,
                state,
                "food",
                (height, width)
            )

            # Exclude implausibly large or tiny masks.
            food_masks = [
                m for m in food_masks
                if 0.001 < m.mean() < 0.75
            ]

            # Reuse the existing image encoding
            # for automatic plate detection.
            ellipse, plate_mask = find_plate(
                processor,
                state,
                height,
                width
            )

    food_union = np.zeros(
        (height, width),
        dtype=bool
    )

    for mask in food_masks:
        food_union |= mask

    # Large masks may indicate an incorrect
    # segmentation of the image background.
    if food_union.mean() > 0.90:
        food_union[:] = False
        food_masks = []

    food_detected = bool(food_union.any())
    plate_detected = plate_mask is not None

    features = {
        "food_detected": int(food_detected),
        "food_instances": len(food_masks),
        "plate_detected": int(plate_detected),
        "food_area_ratio": np.nan,
        "food_bbox_ratio": np.nan,
        "food_width_ratio": np.nan,
        "food_height_ratio": np.nan,
        "food_r_mean": np.nan,
        "food_g_mean": np.nan,
        "food_b_mean": np.nan,
        "plate_area_ratio": np.nan,
        "food_plate_ratio": np.nan,
    }

    if food_detected:

        ys, xs = np.where(food_union)

        box_width = xs.max() - xs.min() + 1
        box_height = ys.max() - ys.min() + 1

        features["food_area_ratio"] = float(
            food_union.mean()
        )

        features["food_bbox_ratio"] = float(
            box_width * box_height
            / (width * height)
        )

        features["food_width_ratio"] = (
            float(box_width / width)
        )

        features["food_height_ratio"] = (
            float(box_height / height)
        )

        food_colors = rgb[food_union]

        for channel, name in enumerate(
            ["food_r_mean", "food_g_mean", "food_b_mean"]
        ):
            features[name] = float(
                food_colors[:, channel].mean() / 255.0
            )

    if plate_detected:

        plate_pixels = int(
            np.count_nonzero(plate_mask)
        )

        features["plate_area_ratio"] = float(
            plate_pixels / (width * height)
        )

        if food_detected:

            intersection = (
                food_union & plate_mask
            )

            features["food_plate_ratio"] = float(
                np.count_nonzero(intersection)
                / plate_pixels
            )

    return features, rgb, food_union, ellipse


# ==========================================
# SAVE A VISUAL PREVIEW
# ==========================================

def save_preview(
    image_path, rgb, food_mask, ellipse
):

    preview = rgb.copy()

    # Highlight detected food in green.
    if food_mask.any():

        green = np.zeros_like(preview)
        green[:, :] = [0, 255, 0]

        blended = (
            0.60 * preview.astype(float)
            + 0.40 * green.astype(float)
        ).astype(np.uint8)

        preview[food_mask] = blended[food_mask]

    # Outline estimated plate in red.
    if ellipse is not None:

        cv2.ellipse(
            preview,
            ellipse,
            (255, 0, 0),
            thickness=3
        )

    image_path = Path(image_path)

    unique_id = hashlib.sha1(
        str(image_path).encode()
    ).hexdigest()[:8]

    filename = (
        f"{image_path.stem}_{unique_id}.jpg"
    )

    Image.fromarray(preview).save(
        PREVIEW_DIR / filename
    )


# ==========================================
# MAIN BATCH PROCESSOR
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit-per-split",
        type=int,
        default=6
    )

    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"]
    )

    parser.add_argument(
        "--preview-limit",
        type=int,
        default=12
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Activate the working "
            "SAM 3 GPU environment."
        )

    df = pd.read_csv(MANIFEST)

    selected = []

    for split in args.splits:

        subset = df[
            df["split"] == split
        ].sort_values(
            ["dish_id", "file_name"]
        )

        if args.limit_per_split > 0:

            # Choose different dishes for the pilot.
            subset = subset.drop_duplicates(
                subset=["dish_id"]
            ).head(args.limit_per_split)

        selected.append(subset)

    selected = pd.concat(
        selected,
        ignore_index=True
    )

    # Read previously processed images.
    completed = set()

    if OUTPUT.exists():

        with open(OUTPUT, newline="") as f:

            reader = csv.DictReader(f)

            completed = {
                row["image_path"]
                for row in reader
            }

    pending = selected[
        ~selected["image_path"].isin(completed)
    ]

    print("Selected images:", len(selected))
    print("Already processed:", len(selected) - len(pending))
    print("Pending images:", len(pending))

    if pending.empty:
        print("Nothing new to process.")
        return

    print("\nLoading SAM 3 model...")

    model = build_sam3_image_model(
        checkpoint_path=str(
            BASE / "checkpoints/sam3.pt"
        ),
        load_from_HF=False,
        bpe_path=str(
            BASE
            / "assets/bpe_simple_vocab_16e6.txt.gz"
        )
    )

    processor = Sam3Processor(model)

    print("SAM 3 ready.\n")

    write_header = not OUTPUT.exists()

    with open(OUTPUT, "a", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=FIELDS
        )

        if write_header:
            writer.writeheader()

        successful = 0

        for _, item in pending.iterrows():

            path = str(item["image_path"])

            try:

                features, rgb, food_mask, ellipse = (
                    extract_features(processor, path)
                )

                record = {
                    "image_path": path,
                    "dish_id": int(item["dish_id"]),
                    "split": item["split"],
                    "actual_weight_g": float(
                        item["total_food_weight"]
                    ),
                    **features
                }

                writer.writerow(record)
                f.flush()

                successful += 1

                print(
                    f"[{successful}/{len(pending)}] "
                    f"{Path(path).name} "
                    f"| food={features['food_detected']} "
                    f"| plate={features['plate_detected']}"
                )

                if successful <= args.preview_limit:

                    save_preview(
                        path, rgb, food_mask, ellipse
                    )

            except Exception as error:

                print(
                    f"FAILED: {path}\n"
                    f"Reason: {error}"
                )

    print("\nBatch completed.")
    print("Saved features to:", OUTPUT)
    print("Preview directory:", PREVIEW_DIR)


if __name__ == "__main__":
    main()
