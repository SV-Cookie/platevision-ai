"""Diagnostic-only: compare SAM 3 prompts against COCO masks for two missed foods.

From WSL project root, with FastAPI stopped:
    python PlateVision_prompt_sweep.py

Requires the previously installed files:
    PlateVision_pilot_sam3_counts.py
    PlateVision_visualize_sam3_vs_coco.py

No model training, changes to backend, or dataset writes. The prompt variants
were chosen after observing the failed test cases: exploratory, not a held-out
benchmark. All prompts use the *true* dataset label, not Gemini recognition.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
import torch

from backend.segmentation import get_sam_processor
from PlateVision_pilot_sam3_counts import FEATURES, choose_pilot_rows
from PlateVision_visualize_sam3_vs_coco import (
    COCO_JSON, coco_masks, masks_from_output, layer_masks,
    annotate_panel, clean_category,
)

OUTPUT_DIR = Path('outputs/ingredient_portion_experiment/prompt_sweep')
PROMPTS = {
    'rib': ['meat ribs', 'ribs', 'pork ribs', 'beef ribs'],
    'lamb-shank': ['lamb shank', 'lamb leg', 'roasted lamb', 'meat on a bone'],
}


def union(masks, height, width):
    if not masks:
        return np.zeros((height, width), dtype=bool)
    return np.logical_or.reduce(np.stack(masks, axis=0), axis=0)


def mask_iou(pred, reference):
    intersection = np.logical_and(pred, reference).sum()
    combined = np.logical_or(pred, reference).sum()
    return float(intersection / combined) if combined else float('nan')


def save_grid(panels, out):
    """Six comparison panels: original, COCO, and four prompt alternatives."""
    target_width = 460
    scaled = []
    for panel in panels:
        new_h = round(panel.height * target_width / panel.width)
        scaled.append(panel.resize((target_width, new_h), Image.Resampling.LANCZOS))
    cell_height = max(p.height for p in scaled)
    canvas = Image.new('RGB', (target_width * 3, cell_height * 2), 'white')
    for idx, panel in enumerate(scaled):
        canvas.paste(panel, ((idx % 3) * target_width, (idx // 3) * cell_height))
    canvas.save(out)


def main():
    if not FEATURES.is_file() or not COCO_JSON.is_file():
        raise SystemExit('Required NutritionVerse features or COCO JSON missing.')

    df = pd.read_csv(FEATURES)
    subset = df.loc[df['split'].astype(str).str.lower().eq('test')].copy()
    # Reproduce deterministic same 10 cases the earlier visual diagnostic used.
    pilot = choose_pilot_rows(subset, 10)
    rows = {str(r.food_name): r for r in pilot}
    missing = [name for name in PROMPTS if name not in rows]
    if missing:
        raise SystemExit(f'Original ten pilot examples not found for: {missing}')

    with COCO_JSON.open(encoding='utf-8') as f:
        coco = json.load(f)
    categories = {int(c['id']): clean_category(c['name']) for c in coco['categories']}
    filenames = {int(im['id']): Path(im['file_name']).name for im in coco['images']}
    ann_by_key = defaultdict(list)
    for ann in coco['annotations']:
        ann_by_key[(filenames.get(int(ann['image_id'])),
                    categories.get(int(ann['category_id'])))].append(ann)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print('=== SAM 3 TEXT PROMPT SWEEP (EXPLORATORY ONLY) ===', flush=True)
    print('Loading SAM 3. Keep FastAPI stopped to conserve GPU memory.', flush=True)
    processor = get_sam_processor()
    results = []
    for food, prompts in PROMPTS.items():
        r = rows[food]
        path = Path(str(r.image_path))
        if not path.is_file():
            print(f'Missing image: {path}')
            continue
        with Image.open(path) as img:
            original = ImageOps.exif_transpose(img).convert('RGB')
        width, height = original.size
        ref_anns = ann_by_key[(path.name, clean_category(food))]
        reference_masks, fallback = coco_masks(ref_anns, width, height)
        reference_union = union(reference_masks, height, width)
        panels = [
            annotate_panel(original, 'ORIGINAL'),
            annotate_panel(layer_masks(original, reference_masks),
                           f'COCO: {len(reference_masks)} masks'),
        ]
        print(f'\n{food} (COCO={len(reference_masks)}; bbox visual fallbacks={fallback})', flush=True)
        for prompt in prompts:
            try:
                # Fresh state for each prompt to avoid prompt-state carry-over.
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    state = processor.set_image(original)
                    output = processor.set_text_prompt(state=state, prompt=prompt)
                masks = masks_from_output(output, width, height)
                del state, output
                pred_union = union(masks, height, width)
                iou = mask_iou(pred_union, reference_union)
                coverage = float(pred_union.mean()) * 100
                print(f'  {prompt:20s} | masks={len(masks):2d} '
                      f'| union IoU={iou:.3f} | image covered={coverage:.1f}%', flush=True)
                title = f'{prompt}: {len(masks)} masks | IoU {iou:.2f}'
                panels.append(annotate_panel(layer_masks(original, masks), title))
                results.append({'food_name': food, 'dish_id': int(r.dish_id),
                                'prompt': prompt, 'coco_count': len(reference_masks),
                                'sam_count': len(masks), 'union_iou': round(iou, 4),
                                'area_percent': round(coverage, 2)})
            except Exception as e:
                print(f'  {prompt:20s} | FAILED {type(e).__name__}: {e}', flush=True)
                panels.append(annotate_panel(original, f'{prompt}: ERROR'))
                results.append({'food_name': food, 'dish_id': int(r.dish_id),
                                'prompt': prompt, 'error': str(e)})
        output_path = OUTPUT_DIR / f'{food}_dish_{int(r.dish_id)}_prompt_comparison.png'
        save_grid(panels, output_path)
        print(f'  Saved image: {output_path}', flush=True)

    if results:
        csv_path = OUTPUT_DIR / 'prompt_sweep_results.csv'
        pd.DataFrame(results).to_csv(csv_path, index=False)
        print(f'\nSaved results CSV: {csv_path}')
    print('IoU compares mask unions to human annotations; it is not a weight-accuracy score.')
    print('These prompts were chosen after viewing the failed cases and must not be treated as an untouched test-set benchmark.')


if __name__ == '__main__':
    main()
