
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from PIL import Image, ImageOps
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor


BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"

FEATURES_CSV = (
    BASE / "dataset/processed/sam3_features.csv"
)

MANIFEST_CSV = (
    BASE / "dataset/processed/nutritionverse_manifest.csv"
)


# ==========================================
# REPRODUCE ORIGINAL RGB FEATURES
# ==========================================

def extract_rgb(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((256, 256))
        pixels = np.asarray(image, dtype=np.float32) / 255.0

    maximum = pixels.max(axis=2)
    minimum = pixels.min(axis=2)

    saturation = (
        (maximum - minimum)
        / np.maximum(maximum, 1e-6)
    )
    brightness = pixels.mean(axis=2)

    h, w = brightness.shape
    center = np.s_[
        h // 4:3 * h // 4,
        w // 4:3 * w // 4
    ]

    features = {}

    for i, color in enumerate(["red", "green", "blue"]):
        features[f"{color}_mean"] = float(
            pixels[:, :, i].mean()
        )
        features[f"{color}_std"] = float(
            pixels[:, :, i].std()
        )

    features["brightness_mean"] = float(brightness.mean())
    features["brightness_std"] = float(brightness.std())
    features["saturation_mean"] = float(saturation.mean())
    features["saturation_std"] = float(saturation.std())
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
        (np.abs(np.diff(brightness, axis=1)) > 0.1).mean()
    )
    features["vertical_edges"] = float(
        (np.abs(np.diff(brightness, axis=0)) > 0.1).mean()
    )

    return features


# ==========================================
# LOAD AND VALIDATE DATA
# ==========================================

sam = pd.read_csv(FEATURES_CSV)
sam = sam.drop_duplicates(
    subset=["image_path"], keep="last"
)

manifest = pd.read_csv(MANIFEST_CSV)

expected_test_dishes = set(
    manifest.loc[
        manifest["split"] == "test", "dish_id"
    ].astype(int)
)

processed_test_dishes = set(
    sam.loc[
        sam["split"] == "test", "dish_id"
    ].astype(int)
)

missing = expected_test_dishes - processed_test_dishes

if missing:
    raise RuntimeError(
        f"Missing {len(missing)} test dishes. "
        "Finish SAM 3 test feature extraction first."
    )

train_count = sam.loc[
    sam["split"] == "train", "dish_id"
].nunique()

if train_count < 150:
    raise RuntimeError(
        f"Only {train_count} training dishes processed. "
        "Expand to at least 150 and rerun "
        "train_sam3_ablation.py first."
    )

bundle = joblib.load(
    MODEL_DIR / "sam3_best_validation_model.joblib"
)

results = pd.read_csv(
    MODEL_DIR / "sam3_ablation_results.csv"
)

rgb_results = results[
    results["experiment"] == "A_RGB"
].sort_values("validation_mae_g")

rgb_model_name = rgb_results.iloc[0]["model"]

print("Extracting matching RGB features...")

rgb_rows = []

for path in sam["image_path"]:
    rgb_rows.append({
        "image_path": path,
        **extract_rgb(path)
    })

rgb_df = pd.DataFrame(rgb_rows)

rgb_columns = [
    col for col in rgb_df.columns
    if col != "image_path"
]

data = sam.merge(
    rgb_df,
    on="image_path",
    validate="one_to_one"
)

train = data[data["split"] == "train"].copy()
test = data[data["split"] == "test"].copy()

assert set(train["dish_id"]).isdisjoint(
    set(test["dish_id"])
)

print("Training dishes:", train["dish_id"].nunique())
print("Test dishes:", test["dish_id"].nunique())


# ==========================================
# RGB-ONLY COMPARISON MODEL
# ==========================================

if rgb_model_name == "Ridge":
    rgb_model = Pipeline([
        ("imputer", SimpleImputer(
            strategy="median", add_indicator=True
        )),
        ("scaler", StandardScaler()),
        ("regressor", Ridge(alpha=10.0))
    ])

elif rgb_model_name == "RandomForest":
    rgb_model = Pipeline([
        ("imputer", SimpleImputer(
            strategy="median", add_indicator=True
        )),
        ("regressor", RandomForestRegressor(
            n_estimators=150,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        ))
    ])

else:
    raise ValueError(
        f"Unknown RGB model: {rgb_model_name}"
    )

rgb_model.fit(
    train[rgb_columns],
    train["actual_weight_g"]
)

rgb_predictions = rgb_model.predict(
    test[rgb_columns]
)


# ==========================================
# SELECTED VALIDATION MODEL
# ==========================================

selected_model = bundle["model"]
selected_features = bundle["features"]

selected_predictions = selected_model.predict(
    test[selected_features]
)

average_weight = train["actual_weight_g"].mean()

constant_predictions = np.full(
    len(test), average_weight
)


# ==========================================
# FAIR DISH-LEVEL EVALUATION
# ==========================================

report = test[
    ["dish_id", "actual_weight_g"]
].copy()

report["constant_prediction_g"] = constant_predictions
report["rgb_prediction_g"] = rgb_predictions
report["selected_prediction_g"] = selected_predictions

# Average predictions across views if multiple
# photographs exist for the same dish.
report = report.groupby(
    "dish_id", as_index=False
).mean(numeric_only=True)

actual = report["actual_weight_g"]


def metrics(predicted):
    errors = (actual - predicted).abs()

    return (
        float(errors.mean()),
        float(errors.median())
    )


baseline_mae, _ = metrics(
    report["constant_prediction_g"]
)

rgb_mae, rgb_median = metrics(
    report["rgb_prediction_g"]
)

selected_mae, selected_median = metrics(
    report["selected_prediction_g"]
)

report["rgb_absolute_error_g"] = (
    actual - report["rgb_prediction_g"]
).abs()

report["selected_absolute_error_g"] = (
    actual - report["selected_prediction_g"]
).abs()

report.to_csv(
    MODEL_DIR / "final_test_predictions.csv",
    index=False
)

summary = pd.DataFrame([
    {
        "model": "Average weight",
        "test_mae_g": baseline_mae
    },
    {
        "model": f"RGB-only {rgb_model_name}",
        "test_mae_g": rgb_mae
    },
    {
        "model": bundle["experiment"],
        "test_mae_g": selected_mae
    },
])

summary.to_csv(
    MODEL_DIR / "final_test_results.csv",
    index=False
)

print("\n=== FINAL TEST EVALUATION ===")
print("Test dishes:", len(report))

print(
    f"Average-weight MAE: {baseline_mae:.2f} g"
)
print(
    f"RGB-only MAE: {rgb_mae:.2f} g"
)
print(
    f"Selected model: {bundle['experiment']}"
)
print(
    f"Selected model MAE: {selected_mae:.2f} g"
)

print("\nMedian absolute errors:")
print(f"RGB-only: {rgb_median:.2f} g")
print(f"Selected model: {selected_median:.2f} g")

if rgb_mae > 0:
    improvement = (
        (rgb_mae - selected_mae) / rgb_mae * 100
    )
    print(
        f"\nChange versus RGB-only: {improvement:.2f}%"
    )

print("\nSaved:")
print("- models/final_test_predictions.csv")
print("- models/final_test_results.csv")
