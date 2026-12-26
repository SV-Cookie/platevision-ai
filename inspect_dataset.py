
from pathlib import Path
import csv

# Main dataset directory
DATASET_DIR = Path("dataset/nutritionverse")

# Locate all files recursively
files = [
    p for p in DATASET_DIR.rglob("*")
    if p.is_file()
]

images = [
    p for p in files
    if p.suffix.lower() in
    {".jpg", ".jpeg", ".png"}
]

csv_files = [
    p for p in files
    if p.suffix.lower() == ".csv"
]

print("=== NUTRITIONVERSE DATASET ===")
print("Total files:", len(files))
print("Images found:", len(images))
print("CSV files found:", len(csv_files))

print("\n=== SAMPLE IMAGE PATHS ===")
for path in images[:5]:
    print(path)

print("\n=== CSV FILE STRUCTURES ===")
for path in csv_files[:10]:
    print("\nFile:", path)

    try:
        with open(
            path, newline="", encoding="utf-8-sig"
        ) as f:
            reader = csv.reader(f)
            headers = next(reader, [])
            print("Columns:", headers[:30])

    except Exception as error:
        print("Could not inspect:", error)

print("\nDataset inspection complete.")
