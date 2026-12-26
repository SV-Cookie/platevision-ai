"""PlateVision | development-only SAM 3 portion-feature transfer evaluation.

Usage (WSL project root, FastAPI stopped):
    python PlateVision_evaluate_sam3_geometry.py --samples 20

This script:
  - Fits TWO small ExtraTrees models on TRAIN COCO annotations ONLY:
       (a) category + count + geometry and (b) category + geometry only.
  - On one VALIDATION image-category pair per distinct dish, compares predictions
    from reference COCO features vs automatic SAM3 features.
  - Includes a category x count baseline trained on TRAIN dishes only.
  - Reports SAM3 detection coverage and errors CONDITIONAL on detection.
  - Uses TRUE dataset food labels as prompts: this is not full-system accuracy.
  - Never updates production API models or modifies training CSVs.

Do not quote these scores as a fresh unbiased benchmark: some sample cases and
prompt options were already examined in previous experiments.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from backend.segmentation import get_sam_processor
from PlateVision_pilot_sam3_counts import FEATURES as DATA_CSV, make_prompt
from PlateVision_visualize_sam3_vs_coco import masks_from_output

OUTPUT = Path('outputs/ingredient_portion_experiment/sam3_geometry_validation.csv')
NUMERICS = ['mask_instance_count', 'mask_area_ratio', 'largest_mask_area_ratio', 'bbox_area_sum_ratio']
GEOMETRY = NUMERICS[1:]
PRIORITY = [
    'rib', 'lamb-shank', 'chicken-wing', 'french-fry', 'stack-of-tofu-4pc',
    'chicken-breast', 'chicken-leg', 'meatloaf', 'cucumber-piece', 'carrot',
]


def select_validation_cases(frame: pd.DataFrame, requested: int) -> pd.DataFrame:
    """At most one photograph and food category per dish; distinct categories first."""
    candidates = (frame.sort_values(['dish_id', 'food_name', 'file_name'])
                  .drop_duplicates(['dish_id', 'food_name']))
    chosen = []
    used_dishes = set()
    used_categories = set()
    for food in PRIORITY + sorted(set(candidates.food_name) - set(PRIORITY)):
        options = candidates.loc[(candidates.food_name == food) &
                                 (~candidates.dish_id.isin(used_dishes))]
        if not len(options):
            continue
        r = options.iloc[0]
        chosen.append(r)
        used_dishes.add(int(r.dish_id))
        used_categories.add(str(r.food_name))
        if len(chosen) == requested:
            break
    if len(chosen) < requested:
        for _, r in candidates.iterrows():
            if int(r.dish_id) in used_dishes:
                continue
            chosen.append(r)
            used_dishes.add(int(r.dish_id))
            if len(chosen) == requested:
                break
    return pd.DataFrame(chosen).reset_index(drop=True)


def build_model(numeric_cols: list[str]) -> Pipeline:
    preprocessor = ColumnTransformer([
        ('numbers', SimpleImputer(strategy='median'), numeric_cols),
        ('category', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['food_name']),
    ])
    model = ExtraTreesRegressor(n_estimators=150, min_samples_leaf=2,
                                max_features=0.9, n_jobs=-1, random_state=42)
    return Pipeline([('preprocess', preprocessor), ('model', model)])


def train_model(data: pd.DataFrame, numeric_cols: list[str]) -> Pipeline:
    cols = ['food_name', *numeric_cols]
    weight_per_view = 1.0 / data.groupby(['dish_id', 'food_name'])['weight_g'].transform('size')
    model = build_model(numeric_cols)
    model.fit(data[cols], data['weight_g'].to_numpy(float),
              model__sample_weight=weight_per_view.to_numpy(float))
    return model


def sam3_features(masks: list[np.ndarray], width: int, height: int) -> dict:
    """Approximate the four numeric COCO columns using SAM3's binary masks."""
    image_area = float(width * height)
    areas = []
    bbox_sum = 0
    for m in masks:
        mask = np.asarray(m, dtype=bool)
        if mask.shape != (height, width):
            raise ValueError(f'Mask has wrong shape: {mask.shape}, expected {(height, width)}')
        area = int(mask.sum())
        if area <= 0:
            continue
        yy, xx = np.where(mask)
        bbox_sum += int(xx.max() - xx.min() + 1) * int(yy.max() - yy.min() + 1)
        areas.append(area)
    return {
        'mask_instance_count': len(areas),
        'mask_area_ratio': sum(areas) / image_area,
        'largest_mask_area_ratio': (max(areas) / image_area) if areas else 0.0,
        'bbox_area_sum_ratio': bbox_sum / image_area,
    }


def category_count_units(train: pd.DataFrame) -> dict:
    one = (train.groupby(['dish_id', 'food_name'], as_index=False)
           .agg(weight_g=('weight_g', 'first'), coco_count=('mask_instance_count', 'median')))
    one = one.loc[one.coco_count > 0].copy()
    one['unit_g'] = one['weight_g'] / one['coco_count']
    return one.groupby('food_name')['unit_g'].median().to_dict()


def print_errors(frame: pd.DataFrame, prefix: str) -> None:
    if not len(frame):
        print('  No detected cases for numeric comparison.')
        return
    target = frame['true_weight_g'].to_numpy(float)
    for label, col in [
        ('Category median fallback', 'category_median_g'),
        ('COCO full model', 'coco_full_g'),
        ('COCO geometry-only model', 'coco_geometry_g'),
        ('SAM3 count baseline', 'sam_count_g'),
        ('SAM3 full model', 'sam_full_g'),
        ('SAM3 geometry-only model', 'sam_geometry_g'),
    ]:
        if col not in frame:
            continue
        p = frame[col].to_numpy(float)
        valid = np.isfinite(p)
        if not valid.any():
            continue
        mae = float(np.mean(np.abs(target[valid] - p[valid])))
        med = float(np.median(np.abs(target[valid] - p[valid])))
        print(f'  {label:27s}: MAE {mae:7.1f} g | MedAE {med:7.1f} g | n={valid.sum()}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--samples', type=int, default=20, help='Validation dishes (1–33)')
    args = ap.parse_args()
    if not 1 <= args.samples <= 33:
        ap.error('--samples must be between 1 and 33')
    if not DATA_CSV.is_file():
        raise SystemExit(f'Missing {DATA_CSV}; generate mask features first.')
    data = pd.read_csv(DATA_CSV)
    required = {'split', 'dish_id', 'food_name', 'weight_g', 'file_name', 'image_path', *NUMERICS}
    if not required.issubset(data.columns):
        raise SystemExit(f'Missing columns: {sorted(required - set(data.columns))}')
    data['split'] = data.split.astype(str).str.strip().str.lower()
    if data.groupby('dish_id')['split'].nunique().gt(1).any():
        raise SystemExit('Dish ID crossed train/val/test splits!')
    train = data.loc[data.split.eq('train')].copy()
    val = data.loc[data.split.eq('val')].copy()
    if train.empty or val.empty:
        raise SystemExit('Need nonempty TRAIN and VALIDATION subsets.')
    selected = select_validation_cases(val, args.samples)
    if selected.empty:
        raise SystemExit('No validation examples were selected.')
    print('\n=== SAM 3 GEOMETRY TRANSFER | DEVELOPMENT VALIDATION ONLY ===')
    print(f'Training: {train.dish_id.nunique()} distinct TRAIN dishes (COCO oracle masks).')
    print(f'Validation: {len(selected)} distinct dishes, one image-category each.')
    print('Prompts use TRUE dataset categories (NOT Gemini).')
    print('Only previously validated prompt change: rib -> "ribs".')
    print('No data from TEST split is loaded into model training.')

    full = train_model(train, NUMERICS)
    geometry = train_model(train, GEOMETRY)
    units = category_count_units(train)
    category_median = (train.drop_duplicates(['dish_id', 'food_name'])
                       .groupby('food_name')['weight_g'].median().to_dict())
    overall_median = float(train.drop_duplicates(['dish_id', 'food_name']).weight_g.median())
    print('Loading SAM 3; stop FastAPI to avoid GPU contention.', flush=True)
    processor = get_sam_processor()
    records = []
    for i, r in selected.iterrows():
        path = Path(str(r.image_path))
        category = str(r.food_name)
        prompt = 'ribs' if category == 'rib' else make_prompt(category)
        entry = {
            'dish_id': int(r.dish_id), 'food_name': category,
            'file_name': str(r.file_name), 'prompt': prompt,
            'true_weight_g': float(r.weight_g),
            'coco_count': int(r.mask_instance_count),
            'category_median_g': float(category_median.get(category, overall_median)),
            'coco_full_g': float(full.predict(pd.DataFrame([r])[['food_name', *NUMERICS]])[0]),
            'coco_geometry_g': float(geometry.predict(pd.DataFrame([r])[['food_name', *GEOMETRY]])[0]),
        }
        if not path.is_file():
            entry.update(status='image_missing', sam_count=np.nan)
            records.append(entry)
            print(f'[{i+1}/{len(selected)}] MISSING {path}', flush=True)
            continue
        try:
            with Image.open(path) as original:
                im = ImageOps.exif_transpose(original).convert('RGB')
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                state = processor.set_image(im)
                result = processor.set_text_prompt(state=state, prompt=prompt)
            masks = masks_from_output(result, im.width, im.height)
            del state, result
            sf = sam3_features(masks, im.width, im.height)
            entry.update({f'sam_{k}': v for k, v in sf.items()})
            entry['sam_count'] = sf['mask_instance_count']
            if sf['mask_instance_count'] == 0:
                entry['status'] = 'no_mask'
            else:
                entry['status'] = 'detected'
                sam_frame = pd.DataFrame([{'food_name': category, **sf}])
                entry['sam_full_g'] = float(full.predict(sam_frame[['food_name', *NUMERICS]])[0])
                entry['sam_geometry_g'] = float(geometry.predict(sam_frame[['food_name', *GEOMETRY]])[0])
                unit = units.get(category)
                entry['sam_count_g'] = sf['mask_instance_count'] * unit if unit is not None else np.nan
            print(f'[{i+1}/{len(selected)}] {category:28s} '
                  f'COCO={int(r.mask_instance_count):2d} SAM3={sf["mask_instance_count"]:2d} '
                  f'| {entry["status"]}', flush=True)
        except Exception as exc:
            entry['status'] = 'error'
            entry['error'] = f'{type(exc).__name__}: {exc}'
            print(f'[{i+1}/{len(selected)}] ERROR {category}: {entry["error"]}', flush=True)
        records.append(entry)

    results = pd.DataFrame(records)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT, index=False)
    detected = results.loc[results.status.eq('detected')].copy()
    print('\n=== VALIDATION SUMMARY (EXPLORATORY) ===')
    print('Cases attempted:', len(results))
    print('SAM 3 detections:', len(detected))
    print('No-mask cases:', int(results.status.eq('no_mask').sum()))
    print('Runtime/image errors:', int(results.status.isin(['error', 'image_missing']).sum()))
    if len(detected):
        error_count = (detected.sam_count.to_numpy(float) - detected.coco_count.to_numpy(float))
        print(f'On detected cases: mean absolute count error = {np.mean(np.abs(error_count)):.2f}')
        print('MAE below is computed on DETECTED cases only; failures are not scored as 0 g:')
        print_errors(detected, 'detected')
    print(f'\nSaved per-example predictions: {OUTPUT}')
    print('These are development-only results: small sample, true food prompts,')
    print('standardized portions, COCO-trained models, and prior test-case inspection.')
    print('Do not use these estimates in FastAPI yet.')


if __name__ == '__main__':
    main()
