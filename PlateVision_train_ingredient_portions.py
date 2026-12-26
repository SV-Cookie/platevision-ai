"""PlateVision: first supervised per-food portion-mass benchmark.

Run in the WSL project root:
    python PlateVision_train_ingredient_portions.py

Requires:
    dataset/processed/nutritionverse_ingredient_mask_features.csv

IMPORTANT:
* Inputs use HUMAN COCO annotations. Results do NOT measure performance with
  SAM 3 masks or Gemini food names on new user photos.
* Multiple image views of a dish share the same ingredient mass. Splits and
  evaluation must be by dish, never by randomly sampled images.
* The dataset's `ingredient_slots` column is not an input: it derives from
  the ingredient ground truth and would leak label information.
* Model selection uses validation only; test is evaluated after selection.
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("dataset/processed/nutritionverse_ingredient_mask_features.csv")
MODEL_PATH = Path("models/ingredient_portion_coco_baseline.joblib")
RESULTS_DIR = Path("outputs/ingredient_portion_experiment")

NUMERIC = [
    "mask_instance_count",
    "mask_area_ratio",
    "largest_mask_area_ratio",
    "bbox_area_sum_ratio",
]
FEATURES = ["food_name", *NUMERIC]
REQUIRED = ["dish_id", "split", "food_name", "weight_g", *NUMERIC]
SEED = 42


def create_model(name):
    if name == "Ridge(log grams)":
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        estimator = Ridge(alpha=20.0)
    elif name == "ExtraTrees(grams)":
        numeric_pipeline = SimpleImputer(strategy="median")
        estimator = ExtraTreesRegressor(
            n_estimators=250,
            min_samples_leaf=2,
            max_features=0.9,
            n_jobs=-1,
            random_state=SEED,
        )
    else:
        raise ValueError(f"Unknown candidate: {name}")

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC),
        (
            "category",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ["food_name"],
        ),
    ])
    return Pipeline([
        ("preprocess", preprocessing),
        ("regressor", estimator),
    ])


def sample_weights(frame):
    # A dish with 10 photos must not count 10x as much as one with one photo.
    count = frame.groupby(["dish_id", "food_name"])["weight_g"].transform("size")
    return 1.0 / count.to_numpy(dtype=float)


def fit_candidate(name, frame):
    model = create_model(name)
    y = frame["weight_g"].to_numpy(dtype=float)
    if name == "Ridge(log grams)":
        y = np.log(y)
    model.fit(
        frame[FEATURES], y,
        regressor__sample_weight=sample_weights(frame),
    )
    return model


def infer_candidate(name, model, frame):
    raw = np.asarray(model.predict(frame[FEATURES]), dtype=float)
    if name == "Ridge(log grams)":
        # Log-target training ensures strictly positive predictions.
        raw = np.exp(np.clip(raw, -12, 12))
    return raw


def get_medians(frame):
    distinct = frame.drop_duplicates(["dish_id", "food_name"])
    category_medians = (
        distinct.groupby("food_name")["weight_g"].median().to_dict()
    )
    global_median = float(distinct["weight_g"].median())
    return category_medians, global_median


def predict_medians(frame, category_medians, global_median):
    return (
        frame["food_name"]
        .map(category_medians)
        .fillna(global_median)
        .to_numpy(dtype=float)
    )


def aggregate_by_dish_category(frame, predictions):
    """Score ONE target per dish and food category, not per image."""
    temp = frame[["dish_id", "food_name", "weight_g"]].copy()
    temp["prediction_g"] = predictions
    consistency = temp.groupby(["dish_id", "food_name"])["weight_g"].agg(
        ["min", "max"]
    )
    if ((consistency["max"] - consistency["min"]) > 1e-5).any():
        raise ValueError("A dish-category has inconsistent ground-truth weights!")
    # A mean across multiple photos is for EVALUATION only; live inference
    # on one uploaded image uses one estimate.
    result = temp.groupby(["dish_id", "food_name"], as_index=False).agg(
        weight_g=("weight_g", "first"),
        prediction_g=("prediction_g", "mean"),
        image_count=("prediction_g", "size"),
    )
    result["absolute_error_g"] = (
        result["weight_g"] - result["prediction_g"]
    ).abs()
    return result


def scores(result):
    return {
        "mae_g": float(mean_absolute_error(result["weight_g"], result["prediction_g"])),
        "median_ae_g": float(median_absolute_error(result["weight_g"], result["prediction_g"])),
        "dish_category_targets": int(len(result)),
        "distinct_dishes": int(result["dish_id"].nunique()),
    }


def print_scores(label, metrics):
    print(
        f"{label:24s} | "
        f"MAE {metrics['mae_g']:8.2f} g | "
        f"Median AE {metrics['median_ae_g']:8.2f} g | "
        f"{metrics['dish_category_targets']} dish-category targets "
        f"({metrics['distinct_dishes']} dishes)"
    )


def main():
    if not DATA_PATH.is_file():
        raise SystemExit(f"Missing {DATA_PATH}. Run mask-feature preparation first.")
    data = pd.read_csv(DATA_PATH)
    missing = sorted(set(REQUIRED) - set(data.columns))
    if missing:
        raise SystemExit(f"Missing required CSV columns: {missing}")
    data["dish_id"] = pd.to_numeric(data["dish_id"], errors="raise").astype(int)
    data["split"] = data["split"].astype(str).str.lower().str.strip()
    data["food_name"] = data["food_name"].astype(str).str.strip()
    for col in ["weight_g", *NUMERIC]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.loc[data["weight_g"].notna() & (data["weight_g"] > 0)].copy()
    if data.empty:
        raise SystemExit("No valid positive-weight training rows!")
    if not set(data["split"]).issubset({"train", "val", "test"}):
        raise SystemExit(f"Unexpected split labels: {sorted(data['split'].unique())}")
    if (data.groupby("dish_id")["split"].nunique() > 1).any():
        raise SystemExit("SPLIT LEAKAGE: images of the same dish cross splits.")
    if data.duplicated(["dish_id", "food_name", "file_name"]).any() if "file_name" in data else False:
        raise SystemExit("Duplicate dish/food/image rows detected.")

    groups = {s: data.loc[data["split"] == s].copy() for s in ("train", "val", "test")}
    if any(g.empty for g in groups.values()):
        raise SystemExit("Need nonempty train, val, and test splits.")
    train, val, test = (groups[s] for s in ("train", "val", "test"))
    print("\n=== PER-FOOD WEIGHT EXPERIMENT: COCO ORACLE MASKS ===")
    for split_name, frame in groups.items():
        print(f"{split_name:5s}: {len(frame):4d} images x categories; "
              f"{frame['dish_id'].nunique():3d} distinct dishes; "
              f"{frame[['dish_id','food_name']].drop_duplicates().shape[0]:3d} targets")
    print("Predictors: food_name + four COCO mask geometry values.")
    print("Excluded: ingredient_slots, dish_id, weight_g, filename, nutrients.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    validation = {}
    fitted = {}
    category_medians, global_median = get_medians(train)
    pred = predict_medians(val, category_medians, global_median)
    result = aggregate_by_dish_category(val, pred)
    validation["Food category median"] = scores(result)
    result.to_csv(RESULTS_DIR / "validation_food_median.csv", index=False)

    candidates = ["Ridge(log grams)", "ExtraTrees(grams)"]
    for name in candidates:
        model = fit_candidate(name, train)
        fitted[name] = model
        pred = infer_candidate(name, model, val)
        result = aggregate_by_dish_category(val, pred)
        validation[name] = scores(result)
        safe = "ridge" if "Ridge" in name else "extratrees"
        result.to_csv(RESULTS_DIR / f"validation_{safe}.csv", index=False)

    print("\n=== VALIDATION (ONE ERROR PER DISH-CATEGORY) ===")
    for name, metrics in sorted(validation.items(), key=lambda item: item[1]["mae_g"]):
        print_scores(name, metrics)

    selected_name = min(validation, key=lambda name: validation[name]["mae_g"])
    print(f"\nSelected using validation MAE ONLY: {selected_name}")

    # Refit winner on all development data, preserving dish-level separation.
    development = pd.concat([train, val], ignore_index=True)
    full_medians, full_global_median = get_medians(development)
    if selected_name == "Food category median":
        chosen_model = None
        test_predictions = predict_medians(test, full_medians, full_global_median)
        target_transform = "category_median"
    else:
        chosen_model = fit_candidate(selected_name, development)
        test_predictions = infer_candidate(selected_name, chosen_model, test)
        target_transform = "exp" if "Ridge" in selected_name else "identity"

    # Also compare the category-only baseline on held-out test for context.
    test_baseline = aggregate_by_dish_category(
        test, predict_medians(test, full_medians, full_global_median)
    )
    test_selected = aggregate_by_dish_category(test, test_predictions)
    test_baseline.to_csv(RESULTS_DIR / "test_food_median.csv", index=False)
    test_selected.sort_values("absolute_error_g", ascending=False).to_csv(
        RESULTS_DIR / "test_selected_model.csv", index=False
    )
    baseline_metrics = scores(test_baseline)
    selected_metrics = scores(test_selected)
    print("\n=== HELD-OUT TEST (EVALUATED AFTER VALIDATION SELECTION) ===")
    print_scores("Food category median", baseline_metrics)
    print_scores(selected_name, selected_metrics)

    print("\nLargest held-out errors:")
    print(test_selected.nlargest(8, "absolute_error_g")[
        ["dish_id", "food_name", "weight_g", "prediction_g", "absolute_error_g"]
    ].round(1).to_string(index=False))

    known_names = set(development["food_name"])
    unknown_test_names = sorted(set(test["food_name"]) - known_names)
    print("\nTest categories not seen in train+val:", unknown_test_names or "(none)")

    # This artifact is an offline experiment, NOT a drop-in weight API model.
    # The live system needs a compatible SAM3 per-ingredient mask generator.
    bundle = {
        "model": chosen_model,
        "model_name": selected_name,
        "feature_columns": FEATURES,
        "numeric_features": NUMERIC,
        "target_transform": target_transform,
        "food_category_medians_g": full_medians,
        "global_median_g": full_global_median,
        "validation_metrics": validation,
        "test_metrics": selected_metrics,
        "test_baseline_metrics": baseline_metrics,
        "mask_source": "human_COCO_ground_truth",
        "live_ready": False,
        "notes": (
            "Experimental model evaluated with human COCO ingredient masks only. "
            "Unvalidated on SAM3 predicted masks, Gemini-derived categories, "
            "and photos outside NutritionVerse. Do not replace existing API weights "
            "with these predictions without additional testing."
        ),
    }
    joblib.dump(bundle, MODEL_PATH)
    summary = {
        "selected_model": selected_name,
        "validation": validation,
        "test_selected": selected_metrics,
        "test_food_median_baseline": baseline_metrics,
        "train_dishes": int(train["dish_id"].nunique()),
        "val_dishes": int(val["dish_id"].nunique()),
        "test_dishes": int(test["dish_id"].nunique()),
        "unknown_test_categories": unknown_test_names,
        "mask_source": "human_COCO_ground_truth",
        "live_ready": False,
    }
    (RESULTS_DIR / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\nSaved experimental model: {MODEL_PATH}")
    print(f"Saved results: {RESULTS_DIR}")
    print("\nIMPORTANT: COCO mask performance is not live SAM 3 performance.")
    print("Do NOT connect this model directly to FastAPI yet.")


if __name__ == "__main__":
    main()
