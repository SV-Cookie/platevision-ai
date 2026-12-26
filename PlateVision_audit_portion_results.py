"""Audit unexpectedly low ingredient-portion MAE on NutritionVerse.

Run: python PlateVision_audit_portion_results.py

This is READ-ONLY. It does not retrain or overwrite the saved model.
Metrics here describe COCO human annotations, not SAM 3 on new images.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

DATA = Path('dataset/processed/nutritionverse_ingredient_mask_features.csv')
MODEL = Path('models/ingredient_portion_coco_baseline.joblib')

if not DATA.exists() or not MODEL.exists():
    raise SystemExit('Missing feature CSV or saved model. Run the earlier training steps first.')

frame = pd.read_csv(DATA)
required = {'split', 'dish_id', 'food_name', 'weight_g', 'mask_instance_count'}
if not required.issubset(frame.columns):
    raise SystemExit(f'Missing required columns: {sorted(required - set(frame.columns))}')
frame['split'] = frame['split'].str.strip().str.lower()
frame['weight_g'] = pd.to_numeric(frame['weight_g'], errors='raise')
frame['mask_instance_count'] = pd.to_numeric(frame['mask_instance_count'], errors='raise')

# Avoid counting multiple images of the same measured dish as new observations.
per_dish = frame.groupby(['split', 'dish_id', 'food_name'], as_index=False).agg(
    weight_g=('weight_g', 'first'),
    median_annotated_instances=('mask_instance_count', 'median'),
    image_views=('weight_g', 'size'),
)

print('\n=== LABEL REPETITION AUDIT (ONE ROW PER DISH-CATEGORY) ===')
print('Dishes:', per_dish['dish_id'].nunique())
print('Targets:', len(per_dish))
print('Average image views per target:', round(float(per_dish['image_views'].mean()), 2))
print('\nFrequent categories: target count / distinct masses / common masses')
for name, g in sorted(per_dish.groupby('food_name'), key=lambda kv: -len(kv[1]))[:16]:
    mass_counts = g['weight_g'].round(1).value_counts().head(4)
    common = ', '.join(f'{mass:g}g ({count} dishes)' for mass, count in mass_counts.items())
    print(f'  {name[:33]:33s} | {len(g):3d} targets | '
          f'{g["weight_g"].round(1).nunique():2d} masses | {common}')

print('\n=== SIMPLE CATEGORY x COUNT BASELINE (TEST) ===')
dev = per_dish[per_dish['split'].isin(['train', 'val'])].copy()
test = per_dish[per_dish['split'].eq('test')].copy()
if dev.empty or test.empty:
    raise SystemExit('Expected non-empty train/val and test splits.')
# This simple baseline estimates a typical mass per annotated visible object
# for each food category. It is learned ONLY from train+validation dishes.
dev['unit_mass_g'] = dev['weight_g'] / dev['median_annotated_instances'].replace(0, np.nan)
unit_medians = dev.groupby('food_name')['unit_mass_g'].median().dropna()
global_unit = float(dev['unit_mass_g'].dropna().median())
test['count_baseline_g'] = (
    test['food_name'].map(unit_medians).fillna(global_unit)
    * test['median_annotated_instances']
)
category_medians = dev.groupby('food_name')['weight_g'].median()
global_mass = float(dev['weight_g'].median())
test['category_median_g'] = test['food_name'].map(category_medians).fillna(global_mass)

for display, col in [('Category median', 'category_median_g'),
                     ('Category x object count', 'count_baseline_g')]:
    err = (test[col] - test['weight_g']).abs()
    print(f'{display:27s} MAE {err.mean():7.2f} g | Median AE {err.median():7.2f} g')

print('\n=== SAVED MODEL: PER-IMAGE VS PER-DISH TEST ERROR ===')
bundle = joblib.load(MODEL)  # Only load your own trusted model file.
model = bundle.get('model')
columns = bundle.get('feature_columns', [])
if model is None:
    print('Saved winner was a non-model baseline; no per-image prediction to audit.')
elif not columns or any(c not in frame.columns for c in columns):
    print('Saved feature columns unavailable; cannot audit predictions.')
else:
    test_images = frame.loc[frame['split'].eq('test')].copy()
    predictions = np.asarray(model.predict(test_images[columns]), dtype=float)
    if bundle.get('target_transform') == 'exp':
        predictions = np.exp(np.clip(predictions, -12, 12))
    test_images['prediction_g'] = predictions
    image_err = (test_images['prediction_g'] - test_images['weight_g']).abs()
    print(f'One image at a time:           MAE {image_err.mean():7.2f} g | '
          f'Median AE {image_err.median():7.2f} g | {len(test_images)} rows')
    dish_preds = test_images.groupby(['dish_id', 'food_name'], as_index=False).agg(
        weight_g=('weight_g', 'first'), prediction_g=('prediction_g', 'mean'))
    dish_err = (dish_preds['prediction_g'] - dish_preds['weight_g']).abs()
    print(f'Averaged across dish views:    MAE {dish_err.mean():7.2f} g | '
          f'Median AE {dish_err.median():7.2f} g | {len(dish_preds)} targets')

print('\nINTERPRETATION: If category x count also has very low MAE, the benchmark')
print('may largely reflect repeated fixed-size portions and accurate human masks.')
print('Neither benchmark validates performance with SAM 3 masks or new food categories.')
