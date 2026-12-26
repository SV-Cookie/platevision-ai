"""PlateVision: verify NutritionVerse ingredient labels against COCO masks.

Run from the project root:
    python PlateVision_prepare_mask_weight_features.py

Produces a per-image, per-food-category feature table from *ground-truth COCO*
annotation geometry. This does NOT use SAM3. COCO masks and inference-time SAM3
masks must be compared before claiming the trained model works on uploads.
"""

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('dataset')
MANIFEST = ROOT / 'processed/nutritionverse_manifest.csv'
INGREDIENTS = ROOT / 'processed/nutritionverse_ingredients_per_dish.csv'
COCO = (ROOT / 'nutritionverse/archive/nutritionverse-manual/'
        'nutritionverse-manual/images/_annotations.coco.json')
OUTPUT = ROOT / 'processed/nutritionverse_ingredient_mask_features.csv'


# Metadata uses a ``-1`` suffix for these four sushi categories,
# whereas COCO uses the same names without it. These are verified
# name-only aliases; the source files are never changed.
NAME_ALIASES = {
    "costco-california-sushi-roll-1": "costco-california-sushi-roll",
    "costco-cucumber-sushi-roll-1": "costco-cucumber-sushi-roll",
    "costco-salad-sushi-roll-1": "costco-salad-sushi-roll",
    "costco-shrimp-sushi-roll-1": "costco-shrimp-sushi-roll",
}


def clean_name(x):
    key = str(x).strip().lower().replace('_', '-').replace(' ', '-')
    return NAME_ALIASES.get(key, key)


def short_examples(items, n=8):
    return ', '.join(map(str, items[:n])) if items else '(none)'


for p in (MANIFEST, INGREDIENTS, COCO):
    if not p.is_file():
        raise SystemExit(f'Missing {p}. Run the earlier ingredient-label preparation first.')

manifest = pd.read_csv(MANIFEST)
ingredients = pd.read_csv(INGREDIENTS)
with COCO.open(encoding='utf-8') as fh:
    coco = json.load(fh)

required_manifest = {'dish_id', 'image_path', 'split'}
required_ingredients = {'dish_id', 'food_name', 'weight_g'}
for table, required, name in (
    (manifest, required_manifest, 'manifest'),
    (ingredients, required_ingredients, 'ingredient labels'),
):
    missing = sorted(required - set(table.columns))
    if missing:
        raise SystemExit(f'Missing columns in {name}: {missing}')

manifest['dish_id'] = manifest['dish_id'].astype(int)
ingredients['dish_id'] = ingredients['dish_id'].astype(int)
if (manifest.groupby('dish_id')['split'].nunique() > 1).any():
    raise SystemExit('Split leakage: one dish has images in several splits.')
manifest = manifest[['dish_id', 'image_path', 'split']].copy()
manifest['file_name'] = manifest['image_path'].map(lambda p: Path(str(p)).name)
ingredients['food_name'] = ingredients['food_name'].astype(str)
ingredients['name_key'] = ingredients['food_name'].map(clean_name)
ingredients['weight_g'] = pd.to_numeric(ingredients['weight_g'], errors='coerce')
ingredients = ingredients[ingredients['weight_g'].notna() & (ingredients['weight_g'] > 0)].copy()

if manifest['file_name'].duplicated().any():
    print('ERROR: Manifest contains repeated image basenames.')
    print(manifest.loc[manifest['file_name'].duplicated(False), 'file_name'].head(10).to_list())
    raise SystemExit('Cannot safely join COCO and manifest on filename.')

# CRITICAL: several ingredient slots can share the *same category* in one dish.
# Sum their measured masses: target is per-food-category MASS ON THE DISH,
# not mass for each instance or for each image.
raw_slots = len(ingredients)
labels = ingredients.groupby(['dish_id', 'name_key'], as_index=False).agg(
    food_name=('food_name', 'first'),
    weight_g=('weight_g', 'sum'),
    ingredient_slots=('weight_g', 'size'),
)

categories = {int(c['id']): str(c['name']) for c in coco['categories']}
cat_names = {clean_name(v) for v in categories.values()}
label_names = set(labels['name_key'])
print('\n=== LABEL / ANNOTATION ALIGNMENT ===')
print('Unique food categories in ingredient metadata:', len(label_names))
print('Applied verified sushi-category aliases:', len(NAME_ALIASES))
print('Unique categories in COCO:', len(cat_names))
print('Names in metadata but NOT in COCO:', sorted(label_names - cat_names))
print('Names in COCO but NOT in metadata:', sorted(cat_names - label_names))
print('Raw ingredient slots:', raw_slots)
print('Aggregated dish-category targets:', len(labels))
print('Slots merged because category repeated on same dish:', raw_slots - len(labels))

coco_imgs = {}
for img in coco.get('images', []):
    filename = Path(str(img['file_name'])).name
    if filename in coco_imgs:
        raise SystemExit(f'Duplicate COCO image basename: {filename}')
    coco_imgs[filename] = img

matched_filenames = set(manifest['file_name']) & set(coco_imgs)
print('\n=== IMAGE ALIGNMENT ===')
print('Manifest images:', len(manifest))
print('COCO images:', len(coco_imgs))
print('Exact filename matches:', len(matched_filenames))
print('Manifest images without a COCO entry:', len(manifest) - len(matched_filenames))
print('Examples missing in COCO:', short_examples(sorted(set(manifest['file_name']) - set(coco_imgs))))

# One image can contain multiple segmentation instances of the same category.
# Sum their COCO annotation areas and bounding geometry; this is NOT a 3D mass.
image_by_id = {int(v['id']): Path(str(v['file_name'])).name for v in coco_imgs.values()}
geometry = defaultdict(lambda: {'area': 0.0, 'bbox_area': 0.0, 'objects': 0, 'largest': 0.0})
invalid_annotations = 0
for ann in coco.get('annotations', []):
    filename = image_by_id.get(int(ann['image_id']))
    cat = categories.get(int(ann['category_id']))
    if filename not in matched_filenames or cat is None:
        continue
    try:
        area = float(ann.get('area') or 0.0)
        bbox = ann.get('bbox') or [0, 0, 0, 0]
        bbox_area = float(bbox[2]) * float(bbox[3])
        if not np.isfinite(area) or area < 0 or not np.isfinite(bbox_area) or bbox_area < 0:
            raise ValueError('Invalid annotation geometry')
    except (ValueError, TypeError, IndexError):
        invalid_annotations += 1
        continue
    g = geometry[(filename, clean_name(cat))]
    g['area'] += area
    g['bbox_area'] += bbox_area
    g['objects'] += 1
    g['largest'] = max(g['largest'], area)

by_dish = defaultdict(set)
for row in labels.itertuples(index=False):
    by_dish[int(row.dish_id)].add(row.name_key)

coco_names_by_file = defaultdict(set)
for (filename, category), g in geometry.items():
    if g['objects']:
        coco_names_by_file[filename].add(category)

pairs_with_label_and_mask = 0
pairs_with_label_no_mask = 0
pairs_with_mask_no_label = 0
matched_image_count = 0
for row in manifest.itertuples(index=False):
    fname = row.file_name
    if fname not in matched_filenames:
        continue
    matched_image_count += 1
    expected = by_dish[int(row.dish_id)]
    observed = coco_names_by_file[fname]
    pairs_with_label_and_mask += len(expected & observed)
    pairs_with_label_no_mask += len(expected - observed)
    pairs_with_mask_no_label += len(observed - expected)

print('\n=== IMAGE–INGREDIENT COVERAGE ===')
print('Matched images with available category annotations:', matched_image_count)
print('Image-category pairs BOTH labeled and annotated:', pairs_with_label_and_mask)
print('Ground-truth image-category pairs missing a mask:', pairs_with_label_no_mask)
print('Annotated image-category pairs with no weight label:', pairs_with_mask_no_label)
print('Invalid geometry annotations skipped:', invalid_annotations)

manifest_by_name = manifest.set_index('file_name')
label_lookup = {(int(r.dish_id), r.name_key): (r.food_name, float(r.weight_g), int(r.ingredient_slots))
                for r in labels.itertuples(index=False)}
rows = []
for (filename, category), g in geometry.items():
    if filename not in manifest_by_name.index or g['objects'] == 0:
        continue
    img = coco_imgs[filename]
    W, H = int(img['width']), int(img['height'])
    if W <= 0 or H <= 0:
        continue
    m = manifest_by_name.loc[filename]
    did = int(m['dish_id'])
    target = label_lookup.get((did, category))
    if target is None:
        continue
    area_pixels = W * H
    rows.append({
        'dish_id': did,
        'file_name': filename,
        'image_path': m['image_path'],
        'split': m['split'],
        'food_name': target[0],
        'weight_g': target[1],
        'ingredient_slots': target[2],
        'image_width': W,
        'image_height': H,
        'mask_instance_count': g['objects'],
        'mask_area_ratio': g['area'] / area_pixels,
        'largest_mask_area_ratio': g['largest'] / area_pixels,
        'bbox_area_sum_ratio': g['bbox_area'] / area_pixels,
    })

result = pd.DataFrame(rows)
if result.empty:
    raise SystemExit('No joined rows! Check COCO image filenames and class names. No output written.')
if result.duplicated(['file_name', 'food_name']).any():
    raise SystemExit('Unexpected duplicate image-category rows; no output written.')
if result.groupby('dish_id')['split'].nunique().gt(1).any():
    raise SystemExit('Split leakage detected in generated table; no output written.')

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
result.sort_values(['split', 'dish_id', 'file_name', 'food_name']).to_csv(OUTPUT, index=False)
print('\n=== PREPARED BASELINE FEATURES ===')
print('Output:', OUTPUT)
print('Rows (image-category pairs):', len(result))
print('Unique dishes:', result['dish_id'].nunique())
print('Unique food categories:', result['food_name'].nunique())
print('Rows by split:', result['split'].value_counts().to_dict())
print('\nExamples:')
print(result[['dish_id', 'food_name', 'weight_g', 'mask_instance_count', 'mask_area_ratio', 'split']]
      .head(10).to_string(index=False))
print('\nIMPORTANT: These use human-annotated COCO masks, not SAM 3 predictions.')
print('Repeated views of one dish are correlated; evaluate by dish_id, not by random images.')
