"""PlateVision | validate SAM 3 prompt variants on VALIDATION dishes only.

Run from ~/platevision-sam3 with FastAPI stopped:
    python PlateVision_validate_prompt_variants.py --per-food 3

Uses the existing feature CSV and COCO annotation metadata. Outputs per-case and
aggregated metrics, without modifying the backend, model or data. This is an
exploratory prompt-development experiment; the test cases previously inspected
must NOT be used for unbiased evaluation of the prompt choices.

Requires the existing project scripts:
  PlateVision_pilot_sam3_counts.py
  PlateVision_visualize_sam3_vs_coco.py
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch

from backend.segmentation import get_sam_processor
from PlateVision_pilot_sam3_counts import FEATURES
from PlateVision_visualize_sam3_vs_coco import (
    COCO_JSON,
    clean_category,
    coco_masks,
    masks_from_output,
)

OUTPUT_DIR = Path("outputs/ingredient_portion_experiment/validation_prompt_sweep")
PROMPTS = {
    "rib": ["meat ribs", "ribs", "beef ribs", "pork ribs"],
    "lamb-shank": [
        "lamb shank", "lamb leg", "roasted lamb",
        "meat on a bone", "bone-in meat", "cooked meat",
    ],
}


def to_union(masks, width, height):
    if not masks:
        return np.zeros((height, width), dtype=bool)
    return np.logical_or.reduce(np.asarray(masks, dtype=bool), axis=0)


def iou(a, b):
    intersection = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)
    return float(intersection / union) if union else float("nan")


def annotations_by_image_and_category(coco):
    filenames = {int(im["id"]): Path(im["file_name"]).name for im in coco["images"]}
    categories = {int(cat["id"]): clean_category(cat["name"]) for cat in coco["categories"]}
    mapping = defaultdict(list)
    for ann in coco["annotations"]:
        filename = filenames.get(int(ann["image_id"]))
        category = categories.get(int(ann["category_id"]))
        if filename and category:
            mapping[(filename, category)].append(ann)
    return mapping


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-food", type=int, default=3,
                        help="Maximum distinct validation dishes per category (1-10)")
    args = parser.parse_args()
    if not 1 <= args.per_food <= 10:
        parser.error("--per-food must be from 1 to 10")
    if not FEATURES.is_file() or not COCO_JSON.is_file():
        raise SystemExit("Missing processed feature CSV or COCO JSON; check paths.")

    data = pd.read_csv(FEATURES)
    required = {"split", "dish_id", "food_name", "image_path", "file_name"}
    if not required.issubset(data.columns):
        raise SystemExit(f"Missing feature columns: {sorted(required - set(data.columns))}")
    data["split"] = data["split"].astype(str).str.lower().str.strip()
    validation = data[data["split"] == "val"].copy()
    if validation.empty:
        raise SystemExit("No validation rows found. Refusing to tune on test rows.")

    with COCO_JSON.open(encoding="utf-8") as handle:
        coco = json.load(handle)
    annotations = annotations_by_image_and_category(coco)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selected = []
    for category in PROMPTS:
        group = validation[validation["food_name"].map(clean_category) == category]
        group = (group.sort_values(["dish_id", "file_name"])
                 .drop_duplicates(subset=["dish_id"], keep="first")
                 .head(args.per_food))
        if group.empty:
            print(f"NOTE: No validation dishes for category '{category}'", flush=True)
        for _, row in group.iterrows():
            selected.append((category, row))
    if not selected:
        raise SystemExit("Neither requested food category occurs in the validation split.")

    print("\n=== SAM 3 PROMPT VALIDATION (NOT TEST DATA) ===", flush=True)
    print(f"Image-category cases: {len(selected)}; one photograph per validation dish.", flush=True)
    print("True food labels are supplied as the prompt category, not Gemini.", flush=True)
    print("Loading SAM 3; FastAPI should be stopped.", flush=True)
    processor = get_sam_processor()

    results = []
    for index, (food, row) in enumerate(selected, 1):
        path = Path(str(row.image_path))
        if not path.is_file():
            print(f"[{index}/{len(selected)}] MISSING IMAGE: {path}", flush=True)
            continue
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        ref_annotations = annotations.get((path.name, food), [])
        ref_masks, bbox_fallback_count = coco_masks(ref_annotations, width, height)
        if not ref_masks:
            print(f"[{index}/{len(selected)}] NO COCO REFERENCE: {path.name} ({food})", flush=True)
            continue
        if bbox_fallback_count:
            print(f"  NOTE: {bbox_fallback_count} COCO mask(s) used bbox fallback."
                  " IoU may be approximate.", flush=True)
        reference = to_union(ref_masks, width, height)
        print(f"[{index}/{len(selected)}] dish {int(row.dish_id)}, {food}, "
              f"COCO count {len(ref_masks)}", flush=True)

        for prompt in PROMPTS[food]:
            try:
                # Fresh state for each prompt; avoid prompt accumulation.
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    state = processor.set_image(image)
                    output = processor.set_text_prompt(state=state, prompt=prompt)
                masks = masks_from_output(output, width, height)
                del state, output
                prediction = to_union(masks, width, height)
                value = iou(prediction, reference)
                count_error = abs(len(masks) - len(ref_masks))
                record = {
                    "dish_id": int(row.dish_id), "file_name": path.name,
                    "food_name": food, "prompt": prompt,
                    "coco_count": len(ref_masks), "sam_count": len(masks),
                    "count_abs_error": count_error,
                    "union_iou": value,
                    "sam_mask_area_percent": float(prediction.mean()) * 100,
                    "detected": int(len(masks) > 0), "error": "",
                }
                print(f"    {prompt:20s} | masks={len(masks):2d} "
                      f"| IoU={value:.3f} | count err={count_error}", flush=True)
            except Exception as exc:
                record = {
                    "dish_id": int(row.dish_id), "file_name": path.name,
                    "food_name": food, "prompt": prompt,
                    "coco_count": len(ref_masks), "sam_count": np.nan,
                    "count_abs_error": np.nan, "union_iou": np.nan,
                    "sam_mask_area_percent": np.nan, "detected": np.nan,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                print(f"    {prompt:20s} | FAILED: {record['error']}", flush=True)
            results.append(record)

    if not results:
        raise SystemExit("No cases processed.")
    raw = pd.DataFrame(results)
    raw_path = OUTPUT_DIR / "per_image_prompt_metrics.csv"
    raw.to_csv(raw_path, index=False)

    valid = raw[raw["error"] == ""].copy()
    if valid.empty:
        raise SystemExit(f"All inferences failed; inspect {raw_path}")
    summary = (valid.groupby(["food_name", "prompt"], as_index=False)
               .agg(cases=("union_iou", "size"),
                    mean_iou=("union_iou", "mean"),
                    median_iou=("union_iou", "median"),
                    mean_count_error=("count_abs_error", "mean"),
                    detection_rate=("detected", "mean")))
    # Ranking is a development aid, not a per-image oracle or calibrated confidence.
    summary = summary.sort_values(
        ["food_name", "mean_iou", "mean_count_error"],
        ascending=[True, False, True],
    )
    summary_path = OUTPUT_DIR / "summary_by_prompt.csv"
    summary.to_csv(summary_path, index=False)
    print("\n=== VALIDATION SUMMARY ===")
    for _, r in summary.iterrows():
        print(f"{r.food_name:12s} | {r.prompt:20s} | n={int(r.cases):2d} "
              f"| mean IoU={r.mean_iou:.3f} | mean count err={r.mean_count_error:.2f} "
              f"| detected={r.detection_rate:.0%}")
    print(f"\nSaved individual results: {raw_path}")
    print(f"Saved summary: {summary_path}")
    print("\nCAUTION: The previously viewed test examples already influenced these prompt candidates.")
    print("This validates variants on different dishes but is not a fresh unbiased test.")
    print("Do not choose the best prompt individually using COCO IoU in the live application.")


if __name__ == "__main__":
    main()
