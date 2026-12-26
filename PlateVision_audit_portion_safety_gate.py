"""PlateVision development-only audit: can TRAIN-only priors flag poor SAM3 portions?

Run from ~/platevision-sam3:
    python PlateVision_audit_portion_safety_gate.py

NO model fitting, SAM3 inference, FastAPI updates, or test-data access.
The guard is exploratory, not a calibrated uncertainty detector.
"""
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_CSV = Path('dataset/processed/nutritionverse_ingredient_mask_features.csv')
VAL_CSV = Path('outputs/ingredient_portion_experiment/sam3_geometry_validation.csv')
OUT = Path('outputs/ingredient_portion_experiment/portion_safety_gate_audit.csv')


def main():
    for path in (TRAIN_CSV, VAL_CSV):
        if not path.is_file():
            raise SystemExit(f'Missing file: {path}')

    features = pd.read_csv(TRAIN_CSV)
    validation = pd.read_csv(VAL_CSV)
    required_train = {'split', 'dish_id', 'food_name', 'weight_g', 'mask_instance_count'}
    required_val = {'dish_id', 'food_name', 'status', 'sam_count', 'sam_full_g', 'true_weight_g'}
    if missing := required_train.difference(features.columns):
        raise SystemExit(f'Missing training columns: {sorted(missing)}')
    if missing := required_val.difference(validation.columns):
        raise SystemExit(f'Missing validation columns: {sorted(missing)}')

    # Limit prior construction to TRAIN only. One dish-category target, not one photo.
    training = features.loc[features['split'].astype(str).str.lower().eq('train')].copy()
    if training.empty:
        raise SystemExit('No TRAIN data found')
    counts = (training.groupby(['dish_id', 'food_name'], as_index=False)
              .agg(coco_count=('mask_instance_count', 'median'), weight_g=('weight_g', 'first')))
    prior = (counts.groupby('food_name')
             .agg(min_count=('coco_count', 'min'), max_count=('coco_count', 'max'),
                  min_weight=('weight_g', 'min'), max_weight=('weight_g', 'max'),
                  training_dishes=('dish_id', 'nunique')))

    results = validation.copy()
    decisions = []
    for _, r in results.iterrows():
        name = str(r['food_name'])
        if r['status'] != 'detected':
            decisions.append(('manual_review', str(r['status'])))
            continue
        if name not in prior.index:
            decisions.append(('manual_review', 'unseen_food_category'))
            continue
        p = prior.loc[name]
        count = pd.to_numeric(r['sam_count'], errors='coerce')
        estimate = pd.to_numeric(r['sam_full_g'], errors='coerce')
        if not np.isfinite(count) or count <= 0 or not np.isfinite(estimate) or estimate <= 0:
            decisions.append(('manual_review', 'invalid_mask_or_weight'))
        elif count < p['min_count'] or count > p['max_count']:
            decisions.append(('manual_review', 'count_outside_train_coco_range'))
        elif estimate < 0.7*p['min_weight'] or estimate > 1.3*p['max_weight']:
            decisions.append(('manual_review', 'weight_outside_train_range_30pct_margin'))
        else:
            decisions.append(('candidate_only', 'passes_basic_train_range_checks'))

    results[['decision', 'reason']] = pd.DataFrame(decisions, index=results.index)
    results['absolute_error_g'] = (pd.to_numeric(results['sam_full_g'], errors='coerce') -
                                  pd.to_numeric(results['true_weight_g'], errors='coerce')).abs()
    results['train_min_count'] = results['food_name'].map(prior['min_count'])
    results['train_max_count'] = results['food_name'].map(prior['max_count'])
    results['train_dishes_for_category'] = results['food_name'].map(prior['training_dishes'])

    valid = results.loc[results['status'].eq('detected') & results['absolute_error_g'].notna()].copy()
    retained = valid.loc[valid['decision'].eq('candidate_only')]
    print('\n=== DEVELOPMENT PORTION RELIABILITY GATE ===')
    print('Total attempted:', len(results))
    print('Detected:', len(valid))
    print('Flagged for manual review:', int(results['decision'].eq('manual_review').sum()))
    print('Candidates passing basic checks:', len(retained))
    if len(valid):
        print(f'All detected: MAE {valid.absolute_error_g.mean():.2f} g, n={len(valid)}')
    if len(retained):
        print(f'Passing subset: MAE {retained.absolute_error_g.mean():.2f} g, n={len(retained)}')
        print('NOTE: Passing-subset MAE is CONDITIONAL on acceptance; not overall accuracy.')
    print('\nReview cases:')
    flagged = results.loc[results['decision'].eq('manual_review'),
                          ['food_name','sam_count','sam_full_g','reason']]
    print(flagged.to_string(index=False) if len(flagged) else '(none)')
    print('\nHighest-error candidates that still pass (guard misses):')
    passing = retained.sort_values('absolute_error_g', ascending=False)[
        ['food_name','sam_count','sam_full_g','true_weight_g','absolute_error_g']]
    print(passing.head(8).round(2).to_string(index=False) if len(passing) else '(none)')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT, index=False)
    print(f'\nSaved: {OUT}')
    print('Exploratory VALIDATION audit only. No TEST data; no deployment guarantee.')


if __name__ == '__main__':
    main()
