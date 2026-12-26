
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from PIL import Image, ImageOps

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


BASE = Path(__file__).resolve().parent

SAM_CSV = BASE / "dataset/processed/sam3_features.csv"

MODEL_DIR = BASE / "models"
MODEL_DIR.mkdir(exist_ok=True)


# ========================================
# ORIGINAL RGB FEATURE EXTRACTION
# ========================================

def extract_rgb_features(path):

    with Image.open(path) as image:
        image = ImageOps.exif_transpose(
            image
        ).convert("RGB")
        image.thumbnail((256, 256))
        pixels = np.asarray(
            image, dtype=np.float32
        ) / 255.0

    maximum = pixels.max(axis=2)
    minimum = pixels.min(axis=2)

    saturation = (
        (maximum - minimum)
        / np.maximum(maximum, 1e-6)
    )

    brightness = pixels.mean(axis=2)

    h, w = brightness.shape

    center = np.s_[
        h // 4: 3 * h // 4,
        w // 4: 3 * w // 4
    ]

    features = {}

    for i, color in enumerate(
        ["red", "green", "blue"]
    ):
        features[f"{color}_mean"] = float(
            pixels[:, :, i].mean()
        )
        features[f"{color}_std"] = float(
            pixels[:, :, i].std()
        )

    features["brightness_mean"] = float(
        brightness.mean()
    )
    features["brightness_std"] = float(
        brightness.std()
    )
    features["saturation_mean"] = float(
        saturation.mean()
    )
    features["saturation_std"] = float(
        saturation.std()
    )
    features["saturated_fraction"] = float(
        (saturation > 0.25).mean()
    )
    features["bright_fraction"] = float(
        (brightness > 0.9).mean()
    )
    features["center_saturation"] = float(
        saturation[center].mean()
    )
    features["center_nonwhite_fraction"] = float(
        (
            (brightness[center] < 0.9)
            | (saturation[center] > 0.2)
        ).mean()
    )
    features["horizontal_edges"] = float(
        (np.abs(
            np.diff(brightness, axis=1)
        ) > 0.1).mean()
    )
    features["vertical_edges"] = float(
        (np.abs(
            np.diff(brightness, axis=0)
        ) > 0.1).mean()
    )

    return features


# ========================================
# LOAD SAM 3 FEATURES
# ========================================

print("Loading SAM 3 features...")

sam = pd.read_csv(SAM_CSV)

sam = sam.drop_duplicates(
    subset=["image_path"],
    keep="last"
)

sam = sam[
    sam["split"].isin(["train", "val"])
].copy()

if sam.empty:
    raise RuntimeError("No train/validation records.")

rgb_records = []

for i, path in enumerate(sam["image_path"]):

    if not Path(path).is_file():
        raise FileNotFoundError(path)

    features = extract_rgb_features(path)

    rgb_records.append({
        "image_path": path,
        **features
    })

    if (i + 1) % 25 == 0:
        print(f"RGB features: {i + 1}/{len(sam)}")

rgb_data = pd.DataFrame(rgb_records)

rgb_columns = [
    c for c in rgb_data.columns
    if c != "image_path"
]

data = sam.merge(
    rgb_data,
    on="image_path",
    how="inner",
    validate="one_to_one"
)


# ========================================
# DEFINE FEATURE GROUPS
# ========================================

food_columns = [
    "food_detected",
    "food_instances",
    "food_area_ratio",
    "food_bbox_ratio",
    "food_width_ratio",
    "food_height_ratio",
    "food_r_mean",
    "food_g_mean",
    "food_b_mean",
]

plate_columns = [
    "plate_detected",
    "plate_area_ratio",
    "food_plate_ratio",
]

feature_sets = {
    "A_RGB": rgb_columns,
    "B_RGB_Food": rgb_columns + food_columns,
    "C_RGB_Food_Plate": (
        rgb_columns + food_columns + plate_columns
    ),
}

all_features = list(dict.fromkeys(
    column
    for columns in feature_sets.values()
    for column in columns
))

for column in all_features:
    data[column] = pd.to_numeric(
        data[column], errors="coerce"
    )

data["actual_weight_g"] = pd.to_numeric(
    data["actual_weight_g"],
    errors="raise"
)


# ========================================
# SPLIT DATA
# ========================================

train = data[data["split"] == "train"].copy()
val = data[data["split"] == "val"].copy()

if train.empty or val.empty:
    raise RuntimeError(
        "Both train and validation require images."
    )

assert set(train["dish_id"]).isdisjoint(
    set(val["dish_id"])
), "Dish leakage between training and validation!"

print("\nTraining images:", len(train))
print("Validation images:", len(val))
print("Training dishes:", train["dish_id"].nunique())
print("Validation dishes:", val["dish_id"].nunique())


# ========================================
# DISH-LEVEL EVALUATION
# ========================================

def evaluate(subset, predictions):

    result = subset[
        ["dish_id", "actual_weight_g"]
    ].copy()

    result["predicted_weight_g"] = predictions

    dish_results = result.groupby(
        "dish_id", as_index=False
    )[
        ["actual_weight_g", "predicted_weight_g"]
    ].mean()

    return mean_absolute_error(
        dish_results["actual_weight_g"],
        dish_results["predicted_weight_g"]
    )


train_average = train["actual_weight_g"].mean()

baseline_predictions = np.full(
    len(val), train_average
)

baseline_mae = evaluate(
    val, baseline_predictions
)

print("\nValidation average-weight baseline MAE:",
      round(baseline_mae, 2), "g")


# ========================================
# TRAIN AND COMPARE MODELS
# ========================================

def make_models():

    return {
        "Ridge": Pipeline([
            ("imputer", SimpleImputer(
                strategy="median",
                add_indicator=True
            )),
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=10.0))
        ]),

        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(
                strategy="median",
                add_indicator=True
            )),
            ("regressor", RandomForestRegressor(
                n_estimators=150,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1
            ))
        ])
    }


results = []
best_mae = float("inf")
best_model = None
best_columns = None
best_name = None
best_predictions = None

for experiment, columns in feature_sets.items():

    print(f"\n=== {experiment} ===")

    X_train = train[columns]
    y_train = train["actual_weight_g"]

    X_val = val[columns]

    for model_name, model in make_models().items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        mae = evaluate(val, predictions)

        print(
            f"{model_name}: {mae:.2f} g MAE"
        )

        results.append({
            "experiment": experiment,
            "model": model_name,
            "validation_mae_g": mae
        })

        if mae < best_mae:

            best_mae = mae
            best_model = model
            best_columns = columns
            best_name = f"{experiment}_{model_name}"
            best_predictions = predictions


# ========================================
# SAVE EXPERIMENT RESULTS
# ========================================

results_df = pd.DataFrame(results).sort_values(
    "validation_mae_g"
)

results_df.to_csv(
    MODEL_DIR / "sam3_ablation_results.csv",
    index=False
)

joblib.dump(
    {
        "model": best_model,
        "features": best_columns,
        "experiment": best_name,
    },
    MODEL_DIR / "sam3_best_validation_model.joblib"
)

prediction_report = val[
    ["image_path", "dish_id", "actual_weight_g"]
].copy()

prediction_report["predicted_weight_g"] = (
    best_predictions
)

prediction_report.to_csv(
    MODEL_DIR / "sam3_validation_predictions.csv",
    index=False
)


# ========================================
# REPORT
# ========================================

print("\n=== ABLATION RESULTS ===")

print(results_df.to_string(index=False))

print("\nValidation baseline MAE:",
      round(baseline_mae, 2), "g")

print("Best configuration:", best_name)

print("Best validation MAE:",
      round(best_mae, 2), "g")

print("\nResults saved to models/")
print("Test set remains untouched.")
