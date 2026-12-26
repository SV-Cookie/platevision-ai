"""Audit NutritionVerse ingredient labels and prepare per-dish/per-image CSVs.

Run from the PlateVision project root with: python PlateVision_prepare_ingredient_labels.py
Requires pandas; does not load SAM 3 or change existing files.
"""
from collections import Counter
import json
from pathlib import Path
import pandas as pd

ROOT = Path('dataset')
META_PATH = ROOT / 'nutritionverse/archive/nutritionverse_dish_metadata3.csv'
MANIFEST_PATH = ROOT / 'processed/nutritionverse_manifest.csv'
COCO_PATH = ROOT / 'nutritionverse/archive/nutritionverse-manual/nutritionverse-manual/images/_annotations.coco.json'
OUT = ROOT / 'processed'

for path in [META_PATH, MANIFEST_PATH, COCO_PATH]:
    if not path.is_file():
        raise SystemExit(f'Missing file: {path}\nRun this script from ~/platevision-sam3')

meta = pd.read_csv(META_PATH)
images = pd.read_csv(MANIFEST_PATH)
for table, name in [(meta, 'metadata'), (images, 'image manifest')]:
    table['dish_id'] = pd.to_numeric(table['dish_id'], errors='raise').astype(int)
    if name == 'metadata' and table['dish_id'].duplicated().any():
        raise SystemExit('Duplicate dish_id found in original metadata. Inspect before proceeding.')

if images.groupby('dish_id')['split'].nunique().max() > 1:
    raise SystemExit('DATA LEAKAGE RISK: same dish_id appears in multiple splits.')

records = []
for _, dish in meta.iterrows():
    did = int(dish['dish_id'])
    for idx in range(1, 8):
        item = dish.get(f'food_item_type_{idx}')
        weight = pd.to_numeric(dish.get(f'food_weight_g_{idx}'), errors='coerce')
        if pd.isna(item) or not str(item).strip() or pd.isna(weight) or float(weight) <= 0:
            continue
        records.append({
            'dish_id': did,
            'item_slot': idx,
            'food_name': str(item).strip(),
            'weight_g': float(weight),
            'calories_kcal': pd.to_numeric(dish.get(f'calories(kCal)_{idx}'), errors='coerce'),
            'protein_g': pd.to_numeric(dish.get(f'protein(g)_{idx}'), errors='coerce'),
            'carbs_g': pd.to_numeric(dish.get(f'carbohydrates(g)_{idx}'), errors='coerce'),
            'fat_g': pd.to_numeric(dish.get(f'fat(g)_{idx}'), errors='coerce'),
        })

if not records:
    raise SystemExit('No positive ingredient weights found; inspect metadata manually.')

dishes = pd.DataFrame(records)
image_keys = images[['dish_id', 'image_path', 'split']].copy()
# Label each photograph with the *same dish-level* ground truth, not a new independent measurement.
per_image = image_keys.merge(dishes, on='dish_id', how='inner', validate='many_to_many')
dish_splits = image_keys[['dish_id', 'split']].drop_duplicates()
per_dish = dishes.merge(dish_splits, on='dish_id', how='inner', validate='many_to_one')

OUT.mkdir(parents=True, exist_ok=True)
per_dish_path = OUT / 'nutritionverse_ingredients_per_dish.csv'
per_image_path = OUT / 'nutritionverse_ingredients_per_image.csv'
per_dish.to_csv(per_dish_path, index=False)
per_image.to_csv(per_image_path, index=False)

print('\n=== INGREDIENT LABEL AUDIT ===')
print('Images in existing manifest:', len(images))
print('Distinct dishes with images:', images['dish_id'].nunique())
print('Distinct dishes with positive ingredient labels:', per_dish['dish_id'].nunique())
print('Ingredient labels (distinct dish-item pairs):', len(per_dish))
print('Image–ingredient training rows (correlated across photos):', len(per_image))
print('Unique food names:', per_dish['food_name'].nunique())
print('Rows by split:', per_dish.groupby('split').size().to_dict())
print('\nExamples of ingredient ground truth:')
print(per_dish[['dish_id', 'food_name', 'weight_g', 'split']].head(12).to_string(index=False))

# Compare ingredient sums with dish totals; report disagreements without rewriting labels.
dish_totals = meta[['dish_id', 'total_food_weight']].copy()
dish_totals['total_food_weight'] = pd.to_numeric(dish_totals['total_food_weight'], errors='coerce')
comparison = per_dish.groupby('dish_id')['weight_g'].sum().reset_index(name='ingredient_sum_g').merge(dish_totals, on='dish_id', how='left')
comparison['absolute_difference_g'] = (comparison['ingredient_sum_g'] - comparison['total_food_weight']).abs()
print('\nIngredient sum vs total dish mass:')
print('  Dishes differing by >1 g:', int((comparison['absolute_difference_g'] > 1).sum()))
print('  Largest difference (g):', round(float(comparison['absolute_difference_g'].max()), 2))
print('\nCSV outputs:')
print(' ', per_dish_path)
print(' ', per_image_path)

# Inspect the COCO annotations before assuming their masks correspond to ingredient labels.
with COCO_PATH.open(encoding='utf-8') as f:
    coco = json.load(f)

cats = {cat['id']: cat.get('name', str(cat['id'])) for cat in coco.get('categories', [])}
annotations = coco.get('annotations', [])
frequencies = Counter(a.get('category_id') for a in annotations)
print('\n=== COCO ANNOTATION AUDIT ===')
print('COCO images:', len(coco.get('images', [])))
print('COCO annotations:', len(annotations))
print('COCO categories:', len(cats))
print('Top category counts:')
for category, number in frequencies.most_common(20):
    print(f'  {cats.get(category, category)}: {number}')
print('First 12 COCO category names:', list(cats.values())[:12])
if annotations:
    first = annotations[0]
    print('Example annotation fields:', sorted(first.keys()))
    print('Segmentation data present:', 'segmentation' in first)
print('\nIMPORTANT: Per-ingredient weights are available, but mask-to-ingredient correspondence must still be verified.')
