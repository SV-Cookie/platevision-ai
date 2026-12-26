
from pathlib import Path
import numpy as np
import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset/nutritionverse"
OUTPUT_DIR = BASE_DIR / "dataset/processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REQUIRED_LABELS = [
    "total_food_weight",
    "total_calories",
    "total_protein",
    "total_fats",
    "total_carbohydrates",
]


# ==========================================
# FIND DATASET FILES
# ==========================================

def find_file(filename):
    matches = list(DATA_DIR.rglob(filename))

    if not matches:
        raise FileNotFoundError(
            f"Cannot find {filename} in {DATA_DIR}"
        )

    return matches[0]


metadata_path = find_file(
    "nutritionverse_dish_metadata3.csv"
)

splits_path = find_file(
    "updated-manual-dataset-splits.csv"
)

image_dir = splits_path.parent / "images"

if not image_dir.is_dir():
    raise FileNotFoundError(
        f"Expected image folder not found: {image_dir}"
    )

print("Metadata:", metadata_path)
print("Splits:", splits_path)
print("Images:", image_dir)


# ==========================================
# LOAD METADATA
# ==========================================

metadata = pd.read_csv(metadata_path)
image_index = pd.read_csv(splits_path)

required_metadata = ["dish_id"] + REQUIRED_LABELS
missing_metadata = [
    name for name in required_metadata
    if name not in metadata.columns
]

if missing_metadata:
    raise ValueError(
        f"Missing metadata columns: {missing_metadata}"
    )

if "file_name" not in image_index.columns:
    raise ValueError(
        "Image index must contain a file_name column."
    )

metadata = metadata[required_metadata].copy()

metadata["dish_id"] = pd.to_numeric(
    metadata["dish_id"], errors="raise"
).astype(int)

if metadata["dish_id"].duplicated().any():
    raise ValueError("Duplicate dish IDs in metadata.")

for column in REQUIRED_LABELS:
    metadata[column] = pd.to_numeric(
        metadata[column], errors="coerce"
    )


# ==========================================
# MATCH IMAGES TO DISH LABELS
# ==========================================

image_index["file_name"] = (
    image_index["file_name"]
    .astype(str)
    .str.replace("\\", "/", regex=False)
    .str.split("/")
    .str[-1]
)

# Expected filename: dish_123_angle1.png
extracted_ids = image_index["file_name"].str.extract(
    r"^dish_(\d+)_"
)[0]

image_index["dish_id"] = pd.to_numeric(
    extracted_ids, errors="coerce"
)

image_index = image_index.dropna(
    subset=["dish_id"]
).copy()

image_index["dish_id"] = (
    image_index["dish_id"].astype(int)
)

dataset = image_index.merge(
    metadata,
    on="dish_id",
    how="inner",
    validate="many_to_one"
)

dataset["image_path"] = dataset["file_name"].map(
    lambda name: str(
        (image_dir / name).resolve()
    )
)

# Discard missing images and invalid labels.
before = len(dataset)

dataset = dataset[
    dataset["image_path"].map(
        lambda path: Path(path).is_file()
    )
].dropna(subset=REQUIRED_LABELS)

dataset = dataset[
    dataset["total_food_weight"] > 0
]

dataset = dataset.drop_duplicates(
    subset=["image_path"]
).copy()

print("\nRows removed during validation:",
      before - len(dataset))

if dataset["dish_id"].nunique() < 15:
    raise ValueError(
        "Too few matched dishes. Check dataset files."
    )


# ==========================================
# TRAIN / VALIDATION / TEST SPLIT
# ==========================================

# Split at dish level, not photograph level.
# This prevents images of the same dish from
# appearing in both training and testing.

dish_ids = np.array(
    sorted(dataset["dish_id"].unique())
)

rng = np.random.default_rng(42)
rng.shuffle(dish_ids)

num_dishes = len(dish_ids)

n_test = max(1, round(0.15 * num_dishes))
n_val = max(1, round(0.15 * num_dishes))

test_ids = set(dish_ids[:n_test])

val_ids = set(
    dish_ids[n_test:n_test + n_val]
)

dataset["split"] = "train"

dataset.loc[
    dataset["dish_id"].isin(val_ids),
    "split"
] = "val"

dataset.loc[
    dataset["dish_id"].isin(test_ids),
    "split"
] = "test"


# ==========================================
# VALIDATE SPLIT
# ==========================================

split_dishes = {
    name: set(
        dataset.loc[
            dataset["split"] == name, "dish_id"
        ]
    )
    for name in ["train", "val", "test"]
}

assert not (
    split_dishes["train"] & split_dishes["val"]
)

assert not (
    split_dishes["train"] & split_dishes["test"]
)

assert not (
    split_dishes["val"] & split_dishes["test"]
)


# ==========================================
# SAVE TRAINING MANIFEST
# ==========================================

columns = [
    "image_path",
    "file_name",
    "dish_id",
    "split",
] + REQUIRED_LABELS

dataset = dataset[columns]

output_path = (
    OUTPUT_DIR / "nutritionverse_manifest.csv"
)

dataset.to_csv(output_path, index=False)


# ==========================================
# REPORT
# ==========================================

print("\n=== DATASET PREPARATION COMPLETE ===")

print("Total images:", len(dataset))
print("Unique dishes:", dataset["dish_id"].nunique())

for name in ["train", "val", "test"]:
    subset = dataset[
        dataset["split"] == name
    ]

    print(
        f"{name}: {len(subset)} images, "
        f"{subset['dish_id'].nunique()} dishes"
    )

# A simple baseline for our future ML comparison.
train_mean = dataset.loc[
    dataset["split"] == "train",
    "total_food_weight"
].mean()

print(
    "\nTraining-set mean weight:",
    round(train_mean, 2), "g"
)

for name in ["val", "test"]:
    subset = dataset[
        dataset["split"] == name
    ]

    mae = (
        subset["total_food_weight"]
        - train_mean
    ).abs().mean()

    print(
        f"Constant-weight baseline {name} MAE:",
        round(mae, 2), "g"
    )

print("\nSaved:", output_path)
print("\nSample records:")
print(dataset.head(3).to_string(index=False))
