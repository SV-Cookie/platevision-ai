
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from PIL import Image, ImageOps
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error


BASE_DIR = Path(__file__).resolve().parent

MANIFEST = (
    BASE_DIR
    / "dataset/processed/nutritionverse_manifest.csv"
)

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)


# Extract inexpensive visual features.
# These are our baseline features, NOT SAM 3 features.
def extract_features(image_path):

    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((256, 256))
        pixels = np.asarray(img, dtype=np.float32) / 255.0

    channel_max = pixels.max(axis=2)
    channel_min = pixels.min(axis=2)

    saturation = (
        (channel_max - channel_min)
        / np.maximum(channel_max, 1e-6)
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
        (np.abs(np.diff(brightness, axis=1)) > 0.1).mean()
    )

    features["vertical_edges"] = float(
        (np.abs(np.diff(brightness, axis=0)) > 0.1).mean()
    )

    return features


# Load dataset.
df = pd.read_csv(MANIFEST)

records = []

print("Extracting image features...")

for index, row in df.iterrows():

    try:
        features = extract_features(row["image_path"])

        features.update({
            "dish_id": int(row["dish_id"]),
            "split": row["split"],
            "actual_weight_g": float(
                row["total_food_weight"]
            )
        })

        records.append(features)

    except Exception as error:
        print("Skipped:", row["image_path"], error)

    if (index + 1) % 50 == 0:
        print(f"Processed {index + 1}/{len(df)}")


data = pd.DataFrame(records)

feature_columns = [
    col for col in data.columns
    if col not in [
        "dish_id", "split", "actual_weight_g"
    ]
]

train = data[data["split"] == "train"]
val = data[data["split"] == "val"]
test = data[data["split"] == "test"]

if any(len(s) == 0 for s in [train, val, test]):
    raise RuntimeError(
        "Train, validation and test must all contain images."
    )


# Evaluate at dish level because multiple
# photographs may belong to the same dish.
def dish_mae(subset, predictions):

    results = subset[
        ["dish_id", "actual_weight_g"]
    ].copy()

    results["prediction_g"] = predictions

    grouped = results.groupby("dish_id")[
        ["actual_weight_g", "prediction_g"]
    ].mean()

    return mean_absolute_error(
        grouped["actual_weight_g"],
        grouped["prediction_g"]
    )


X_train = train[feature_columns]
y_train = train["actual_weight_g"]

X_val = val[feature_columns]
X_test = test[feature_columns]


models = {
    "ridge": make_pipeline(
        StandardScaler(),
        Ridge(alpha=10.0)
    ),
    "random_forest": RandomForestRegressor(
        n_estimators=150,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )
}

scores = {}

print("\n=== VALIDATION RESULTS ===")

train_average = float(y_train.mean())

baseline_predictions = np.full(
    len(val), train_average
)

print(
    "Mean-weight baseline MAE:",
    round(dish_mae(val, baseline_predictions), 2),
    "g"
)

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    scores[name] = dish_mae(
        val, predictions
    )

    print(
        f"{name} MAE:",
        round(scores[name], 2),
        "g"
    )


# Choose model using validation data only.
best_name = min(scores, key=scores.get)
best_model = models[best_name]

print("\nSelected model:", best_name)


# Final held-out test evaluation.
test_predictions = best_model.predict(X_test)

test_mae = dish_mae(test, test_predictions)

test_baseline = dish_mae(
    test,
    np.full(len(test), train_average)
)

print("\n=== FINAL TEST RESULTS ===")

print("Test dishes:", test["dish_id"].nunique())

print(
    "Baseline MAE:",
    round(test_baseline, 2), "g"
)

print(
    "Trained model MAE:",
    round(test_mae, 2), "g"
)


# Save model and extracted features.
joblib.dump(
    best_model,
    MODEL_DIR / "weight_baseline.joblib"
)

data.to_csv(
    MODEL_DIR / "baseline_features.csv",
    index=False
)

print("\nModel saved successfully.")
