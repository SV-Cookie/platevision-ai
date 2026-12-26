"""PlateVision: pilot test of live SAM 3 instance counts against COCO reference counts.

Run from the WSL project root with FastAPI stopped:
    python PlateVision_pilot_sam3_counts.py

Optional: --samples 5 (default 10)

This is NOT an accuracy evaluation of deployed food-weight prediction:
* Test prompts use the dataset's TRUE food labels, not Gemini outputs.
* Counts from SAM 3 may not correspond to COCO annotated instances.
* The category-unit-mass diagnostic uses standardized NutritionVerse food labels.
* Only a few distinct held-out dishes are inspected.
No model weights or datasets are modified.
"""

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch

from backend.segmentation import get_sam_processor

FEATURES = Path('dataset/processed/nutritionverse_ingredient_mask_features.csv')
OUTPUT = Path('outputs/ingredient_portion_experiment/sam3_pilot_counts.csv')

# Presentation-friendly prompts for a few category names. These change only the
# text sent to SAM 3; they do not change dataset ground-truth categories.
PROMPT_ALIASES = {
    'french-fry': 'french fries',
    'chicken-wing': 'chicken wings',
    'chicken-leg': 'chicken legs',
    'chicken-breast': 'chicken breast',
    'rib': 'meat ribs',
    'meatloaf': 'meatloaf',
    'cucumber-piece': 'cucumber pieces',
    'stack-of-tofu-4pc': 'tofu pieces',
    'costco-egg': 'egg',
    'half-bread-loaf': 'bread',
    'salad-chicken-strip': 'chicken strips',
}

PRIORITIES = [
    'chicken-wing', 'french-fry', 'rib', 'chicken-leg', 'meatloaf',
    'cucumber-piece', 'stack-of-tofu-4pc', 'chicken-breast',
    'salad-chicken-strip', 'costco-egg', 'lamb-shank', 'carrot',
]


def make_prompt(food):
    if food in PROMPT_ALIASES:
        return PROMPT_ALIASES[food]
    cleaned = re.sub(r'-1$', '', str(food)).replace('-', ' ').strip()
    return cleaned


def choose_pilot_rows(test_rows, n):
    # One photograph per dish-category. Avoid repeatedly scoring the same dish;
    # seek a mix of food categories where the held-out split allows it.
    table = (test_rows.sort_values(['dish_id', 'food_name', 'file_name'])
             .drop_duplicates(['dish_id', 'food_name']))
    picked, used_dishes, used_categories = [], set(), set()
    for category in PRIORITIES:
        choices = table.loc[(table.food_name == category) &
                            (~table.dish_id.isin(used_dishes))]
        if len(choices):
            row = choices.iloc[0]
            picked.append(row)
            used_dishes.add(int(row.dish_id))
            used_categories.add(row.food_name)
        if len(picked) >= n:
            return picked
    for _, row in table.iterrows():
        if len(picked) >= n:
            break
        if int(row.dish_id) in used_dishes or row.food_name in used_categories:
            continue
        picked.append(row)
        used_dishes.add(int(row.dish_id))
        used_categories.add(row.food_name)
    for _, row in table.iterrows():
        if len(picked) >= n:
            break
        if int(row.dish_id) in used_dishes:
            continue
        picked.append(row)
        used_dishes.add(int(row.dish_id))
    return picked


def mass_per_instance(frame):
    # Uses ONLY train+validation dishes, each dish-category counted once.
    dev = frame.loc[frame.split.isin(['train', 'val'])].copy()
    one_target = (dev.groupby(['dish_id', 'food_name'], as_index=False)
                  .agg(weight_g=('weight_g', 'first'),
                       count=('mask_instance_count', 'median')))
    one_target = one_target.loc[one_target['count'] > 0].copy()
    one_target['g_per_instance'] = one_target['weight_g'] / one_target['count']
    return one_target.groupby('food_name')['g_per_instance'].median().to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', type=int, default=10)
    args = ap.parse_args()
    if args.samples < 1 or args.samples > 30:
        raise SystemExit('--samples must be between 1 and 30.')
    if not FEATURES.is_file():
        raise SystemExit(f'Missing {FEATURES}; run the feature-preparation script first.')

    data = pd.read_csv(FEATURES)
    required = {'split', 'dish_id', 'image_path', 'file_name', 'food_name',
                'weight_g', 'mask_instance_count'}
    if not required.issubset(data.columns):
        raise SystemExit(f'Missing feature columns: {sorted(required - set(data.columns))}')
    data['split'] = data['split'].str.strip().str.lower()
    test = data.loc[data.split.eq('test')].copy()
    if test.empty:
        raise SystemExit('No held-out test rows available.')
    candidates = choose_pilot_rows(test, args.samples)
    if not candidates:
        raise SystemExit('No test samples selected.')
    units = mass_per_instance(data)

    print('\n=== SAM 3 vs COCO INSTANCE-COUNT PILOT ===')
    print(f'Selected {len(candidates)} image-category examples from distinct test dishes.')
    print('Using dataset category names as text prompts (not Gemini).')
    print('Loading your existing cached SAM 3 processor...', flush=True)
    processor = get_sam_processor()
    results = []
    for i, r in enumerate(candidates, 1):
        path = Path(str(r.image_path))
        prompt = make_prompt(str(r.food_name))
        if not path.is_file():
            print(f'[{i}/{len(candidates)}] Image missing: {path}', flush=True)
            continue
        try:
            with Image.open(path) as original:
                image = ImageOps.exif_transpose(original).convert('RGB')
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                state = processor.set_image(image)
                output = processor.set_text_prompt(state=state, prompt=prompt)
            masks = output.get('masks') if isinstance(output, dict) else None
            if masks is None:
                raise RuntimeError('SAM 3 output did not include masks.')
            sam_count = int(len(masks))
            # Avoid retaining model output tensors between requests.
            del output, masks, state
        except Exception as exc:
            print(f'[{i}/{len(candidates)}] FAILED {r.food_name}: {type(exc).__name__}: {exc}', flush=True)
            continue

        coco_count = int(round(float(r.mask_instance_count)))
        unit_g = units.get(str(r.food_name), np.nan)
        gt_weight = float(r.weight_g)
        sam_mass = sam_count * unit_g if np.isfinite(unit_g) else np.nan
        coco_mass = coco_count * unit_g if np.isfinite(unit_g) else np.nan
        record = {
            'dish_id': int(r.dish_id),
            'food_name': str(r.food_name), 'prompt': prompt,
            'file_name': str(r.file_name),
            'coco_count': coco_count, 'sam3_count': sam_count,
            'count_difference': sam_count - coco_count,
            'true_weight_g': round(gt_weight, 2),
            'train_unit_mass_g': round(unit_g, 3) if np.isfinite(unit_g) else np.nan,
            'estimated_weight_sam3_g': round(sam_mass, 2) if np.isfinite(sam_mass) else np.nan,
            'estimated_weight_coco_g': round(coco_mass, 2) if np.isfinite(coco_mass) else np.nan,
        }
        results.append(record)
        print(f'[{i}/{len(candidates)}] {str(r.food_name):29s} '
              f'COCO={coco_count:2d} SAM3={sam_count:2d} '
              f'(prompt: {prompt})', flush=True)

    if not results:
        raise SystemExit('No successful inferences. Inspect errors above.')
    output = pd.DataFrame(results)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT, index=False)
    correct = (output['coco_count'] == output['sam3_count'])
    print('\n=== PILOT SUMMARY (NOT DEPLOYMENT ACCURACY) ===')
    print('Successful examples:', len(output))
    print(f'Exact count matches: {correct.sum()}/{len(output)} ({correct.mean()*100:.1f}%)')
    print(f'Mean absolute count error: {output.count_difference.abs().mean():.2f} objects')
    print(f'Examples with no SAM 3 mask: {(output.sam3_count == 0).sum()}')
    valid = output.dropna(subset=['estimated_weight_sam3_g', 'estimated_weight_coco_g'])
    if len(valid):
        print(f'Illustrative mass MAE from COCO counts: '
              f'{(valid.estimated_weight_coco_g - valid.true_weight_g).abs().mean():.1f} g')
        print(f'Illustrative mass MAE from SAM3 counts: '
              f'{(valid.estimated_weight_sam3_g - valid.true_weight_g).abs().mean():.1f} g')
        print('These numbers use TRUE dataset labels and fixed-category portion conventions.')
    print(f'Saved comparison: {OUTPUT}')
    print('This pilot is intentionally small. Do not use its MAE as a final benchmark.')


if __name__ == '__main__':
    main()
