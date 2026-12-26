"""Visual diagnostic: SAM 3 instance masks versus NutritionVerse COCO annotations.

Run from the PlateVision WSL project root with FastAPI stopped:
  python PlateVision_visualize_sam3_vs_coco.py

Optional:
  python PlateVision_visualize_sam3_vs_coco.py --foods chicken-wing french-fry rib

Saves side-by-side comparison PNGs. Read-only for trained models and dataset.
Uses dataset true food names as prompts; NOT deployment evaluation.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
import torch

from backend.segmentation import get_sam_processor
from PlateVision_pilot_sam3_counts import FEATURES, choose_pilot_rows, make_prompt

COCO_JSON = Path(
    'dataset/nutritionverse/archive/nutritionverse-manual/'
    'nutritionverse-manual/images/_annotations.coco.json'
)
OUTPUT_DIR = Path('outputs/ingredient_portion_experiment/sam3_visual_diagnostics')
DEFAULT_FOODS = ['chicken-wing', 'french-fry', 'rib', 'stack-of-tofu-4pc', 'lamb-shank']
PALETTE = [
    (239, 68, 68), (34, 197, 94), (59, 130, 246),
    (245, 158, 11), (168, 85, 247), (20, 184, 166),
    (236, 72, 153), (234, 179, 8),
]


def clean_category(name):
    name = str(name).strip().lower().replace(' ', '-').replace('_', '-')
    return name.removesuffix('-1') if name.startswith('costco-') else name


def masks_from_output(output, width, height):
    raw = output.get('masks') if isinstance(output, dict) else None
    if raw is None:
        raise ValueError("SAM 3 returned no 'masks' field")
    if isinstance(raw, torch.Tensor):
        array = raw.detach().float().cpu().numpy()
    elif isinstance(raw, (list, tuple)):
        items = []
        for mask in raw:
            if isinstance(mask, torch.Tensor):
                mask = mask.detach().float().cpu().numpy()
            items.append(np.asarray(mask).squeeze())
        if not items:
            return []
        array = np.stack(items)
    else:
        array = np.asarray(raw)
    # Shape is typically N x 1 x H x W or N x H x W.
    if array.ndim == 4 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim == 2:
        array = array[None]
    if array.ndim != 3:
        raise ValueError(f'Unexpected SAM 3 mask shape: {array.shape}')
    results = []
    for mask in array:
        binary = np.asarray(mask > 0.5, dtype=np.uint8)
        if binary.shape != (height, width):
            binary = np.asarray(
                Image.fromarray(binary * 255).resize((width, height), Image.Resampling.NEAREST)
            ) > 127
        results.append(binary.astype(bool))
    return results


def layer_masks(image, masks):
    base = image.convert('RGBA')
    for n, mask in enumerate(masks):
        color = PALETTE[n % len(PALETTE)]
        alpha = np.asarray(mask, dtype=np.uint8) * 110
        if not alpha.any():
            continue
        overlay = Image.new('RGBA', image.size, color + (0,))
        overlay.putalpha(Image.fromarray(alpha, mode='L'))
        base = Image.alpha_composite(base, overlay)
    return base.convert('RGB')


def coco_masks(annotations, width, height):
    masks = []
    fallbacks = 0
    for ann in annotations:
        canvas = Image.new('L', (width, height), 0)
        draw = ImageDraw.Draw(canvas)
        segments = ann.get('segmentation')
        polygons_drawn = 0
        if isinstance(segments, list):
            for p in segments:
                if not isinstance(p, list) or len(p) < 6:
                    continue
                points = list(zip(p[::2], p[1::2]))
                draw.polygon(points, fill=255)
                polygons_drawn += 1
        if polygons_drawn == 0:
            # Clearly marked approximate box for RLE/no polygon; only a visualization fallback.
            x, y, w, h = ann.get('bbox', [0, 0, 0, 0])
            draw.rectangle([x, y, x + w, y + h], fill=255)
            fallbacks += 1
        masks.append(np.asarray(canvas) > 0)
    return masks, fallbacks


def annotate_panel(image, title):
    bar_height = 42
    result = Image.new('RGB', (image.width, image.height + bar_height), 'white')
    result.paste(image, (0, bar_height))
    draw = ImageDraw.Draw(result)
    draw.text((10, 12), title, fill='black')
    return result


def iou_and_areas(masks):
    if not masks:
        return [], None
    areas = [round(float(mask.mean()) * 100, 2) for mask in masks]
    overlap = []
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            a, b = masks[i], masks[j]
            union = np.logical_or(a, b).sum()
            if union:
                overlap.append(float(np.logical_and(a, b).sum() / union))
    return areas, (round(max(overlap), 3) if overlap else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--foods', nargs='+', default=DEFAULT_FOODS,
                        help='Food categories among the original 10-case pilot.')
    args = parser.parse_args()
    if not FEATURES.is_file():
        raise SystemExit(f'Feature CSV not found: {FEATURES}')
    if not COCO_JSON.is_file():
        raise SystemExit(f'COCO JSON not found: {COCO_JSON}')

    data = pd.read_csv(FEATURES)
    test = data.loc[data['split'].astype(str).str.lower().eq('test')]
    # Same deterministic selection order as the earlier 10-sample pilot.
    rows = choose_pilot_rows(test, 10)
    selected = [r for r in rows if r.food_name in args.foods]
    if not selected:
        raise SystemExit(f'No matching pilot examples for {args.foods}')

    with COCO_JSON.open(encoding='utf-8') as handle:
        coco = json.load(handle)
    categories = {int(c['id']): clean_category(c['name']) for c in coco['categories']}
    images = {int(im['id']): Path(im['file_name']).name for im in coco['images']}
    anns = defaultdict(list)
    for ann in coco['annotations']:
        key = (images.get(int(ann['image_id'])), categories.get(int(ann['category_id'])))
        anns[key].append(ann)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f'Inspecting {len(selected)} of the original ten test cases.')
    print('Loading SAM 3 (FastAPI should be stopped)...', flush=True)
    processor = get_sam_processor()

    for index, r in enumerate(selected, 1):
        file = Path(str(r.image_path))
        prompt = make_prompt(str(r.food_name))
        category = clean_category(r.food_name)
        if not file.is_file():
            print(f'{index}: missing image {file}')
            continue
        try:
            with Image.open(file) as im:
                image = ImageOps.exif_transpose(im).convert('RGB')
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                state = processor.set_image(image)
                result = processor.set_text_prompt(state=state, prompt=prompt)
            sam_masks = masks_from_output(result, image.width, image.height)
            del state, result
        except Exception as e:
            print(f'{index}: {category}: FAILED {type(e).__name__}: {e}', flush=True)
            continue

        ref_anns = anns.get((file.name, category), [])
        ref_masks, fallback_count = coco_masks(ref_anns, image.width, image.height)
        # Resize panels only after creating masks at source size.
        panels = [
            annotate_panel(image, f'ORIGINAL | {category}'),
            annotate_panel(layer_masks(image, ref_masks), f'COCO | {len(ref_masks)} annotated'),
            annotate_panel(layer_masks(image, sam_masks), f'SAM 3 | {len(sam_masks)} masks | {prompt}'),
        ]
        display_width = 520
        resized = []
        for panel in panels:
            h = round(panel.height * display_width / panel.width)
            resized.append(panel.resize((display_width, h), Image.Resampling.LANCZOS))
        height = max(p.height for p in resized)
        canvas = Image.new('RGB', (display_width * 3, height), 'white')
        for j, panel in enumerate(resized):
            canvas.paste(panel, (j * display_width, 0))
        path = OUTPUT_DIR / f'{index:02d}_{category}_dish_{int(r.dish_id)}.png'
        canvas.save(path)
        areas, maximum_iou = iou_and_areas(sam_masks)
        print(f'[{index}/{len(selected)}] {category}: COCO={len(ref_masks)}, '
              f'SAM3={len(sam_masks)} | SAM mask areas (%): {areas} | '
              f'max pair IoU={maximum_iou} | COCO bbox fallbacks={fallback_count}')
        print(f'  Image: {path}', flush=True)

    print(f'\nOpen the comparison images in: {OUTPUT_DIR}')
    print('Colors distinguish detected instances; the images are qualitative diagnostics.')
    print('This does not retrain the model or estimate deployment accuracy.')


if __name__ == '__main__':
    main()
