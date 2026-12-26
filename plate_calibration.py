import cv2
import json
import csv
import numpy as np

from pathlib import Path
from PIL import Image


# ========================================
# STEP 1: CONFIGURATION
# ========================================

IMAGE_PATH = Path(
    "test_images/project_test_image_2.png"
)

OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(exist_ok=True)

# Optional: enter your measured plate diameter
# in centimetres, e.g. 24.0.
# Leave as None if you haven't measured it yet.
PLATE_DIAMETER_CM = None

# Use this only if automatic detection fails.
# Format: (center_x, center_y, radius_pixels)
MANUAL_CIRCLE = None


# ========================================
# STEP 2: LOAD IMAGE
# ========================================

image = np.array(
    Image.open(IMAGE_PATH).convert("RGB")
)

height, width = image.shape[:2]

print("Image loaded")
print(f"Image dimensions: {width} x {height}")


# ========================================
# STEP 3: IMPROVED PLATE DETECTION
# ========================================

print("\nDetecting plate using OpenCV...")

if MANUAL_CIRCLE is not None:

    # Use manual calibration if provided
    x, y, radius = MANUAL_CIRCLE

else:

    # 1. Convert image to grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    # 2. Apply Gaussian Blur to reduce noise
    blurred = cv2.GaussianBlur(
        gray,
        (9, 9),
        2
    )

    # 3. Detect image edges using Canny
    edges = cv2.Canny(
        blurred,
        threshold1=35,
        threshold2=100
    )

    # Save edge detection result
    cv2.imwrite(
        str(OUTPUT_DIR / "plate_edges.png"),
        edges
    )

    print("Edge detection completed")

    # 4. Detect circles using Hough Transform
    min_dimension = min(height, width)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,

        dp=1.2,
        minDist=min_dimension * 0.4,

        param1=100,
        param2=45,

        minRadius=int(min_dimension * 0.32),
        maxRadius=int(min_dimension * 0.48)
    )

    if circles is None:
        raise RuntimeError(
            "No circles detected. "
            "Try manual calibration."
        )

    # 5. Filter detected circles
    candidates = np.round(
        circles[0]
    ).astype(int)

    valid_circles = []

    for cx, cy, r in candidates:

        # Ensure circle fits inside image
        fits_image = (
            cx - r >= 0
            and cy - r >= 0
            and cx + r < width
            and cy + r < height
        )

        # Prefer circles near image center
        distance = np.hypot(
            cx - width / 2,
            cy - height / 2
        )

        near_center = distance < min_dimension * 0.2

        if fits_image and near_center:
            valid_circles.append((cx, cy, r))

    if not valid_circles:
        raise RuntimeError(
            "No plausible plate circles detected."
        )

    # 6. Select the largest valid circle
    x, y, radius = max(
        valid_circles,
        key=lambda circle: circle[2]
    )


print("\nPlate detection results:")
print(f"Center: ({x}, {y})")
print(f"Radius: {radius} pixels")



# ========================================
# STEP 4: CREATE PLATE MASK
# ========================================

plate_mask = np.zeros(
    (height, width),
    dtype=np.uint8
)

cv2.circle(
    plate_mask,
    (int(x), int(y)),
    int(radius),
    1,
    thickness=-1
)

plate_pixels = int(
    np.count_nonzero(plate_mask)
)

print(f"Plate area: {plate_pixels} pixels")


# ========================================
# STEP 5: VISUALIZE PLATE DETECTION
# ========================================

preview = image.copy()

cv2.circle(
    preview,
    (int(x), int(y)),
    int(radius),
    (255, 0, 0),
    thickness=4
)

cv2.circle(
    preview,
    (int(x), int(y)),
    5,
    (0, 255, 0),
    thickness=-1
)

Image.fromarray(preview).save(
    OUTPUT_DIR / "plate_calibration_preview.jpg"
)

print("Plate preview saved")


# ========================================
# STEP 6: LOAD FOOD SEGMENTATION MASKS
# ========================================

with open(OUTPUT_DIR / "food_areas.json") as f:
    food_data = json.load(f)

masks = []

for food in food_data:

    mask_path = OUTPUT_DIR / food["mask_file"]

    mask = np.array(
        Image.open(mask_path).convert("L")
    ) > 127

    if mask.shape != (height, width):
        raise ValueError(
            f"Incorrect mask dimensions: {mask_path}"
        )

    # Keep only pixels inside detected plate
    mask = mask & (plate_mask > 0)

    masks.append(mask)


# ========================================
# STEP 7: CHECK FOR OVERLAPPING MASKS
# ========================================

if not masks:
    raise RuntimeError("No food masks available")

mask_stack = np.stack(masks)

# Count how many foods claim each pixel
claims = mask_stack.sum(axis=0)

overlap_pixels = int(
    np.count_nonzero(claims > 1)
)

print(
    f"\nOverlapping food pixels: {overlap_pixels}"
)

# Only count unambiguous food pixels.
# Overlapping pixels are excluded rather
# than counted more than once.


# ========================================
# STEP 8: CALCULATE NORMALIZED FOOD AREAS
# ========================================

results = []

for food, mask in zip(food_data, masks):

    exclusive_mask = mask & (claims == 1)

    food_pixels = int(
        np.count_nonzero(exclusive_mask)
    )

    relative_area = food_pixels / plate_pixels

    # Optional conversion to projected cm2
    projected_cm2 = ""

    if PLATE_DIAMETER_CM is not None:

        physical_plate_area = (
            np.pi * (PLATE_DIAMETER_CM / 2) ** 2
        )

        projected_cm2 = (
            relative_area * physical_plate_area
        )

    results.append({
        "food": food["food"],
        "pixel_area": food_pixels,
        "relative_area": relative_area,
        "projected_cm2": projected_cm2
    })

    print(
        f"{food['food']}: "
        f"{food_pixels} pixels, "
        f"{relative_area:.2%} of plate"
    )


# ========================================
# STEP 9: SAVE RESULTS
# ========================================

csv_path = OUTPUT_DIR / "normalized_food_areas.csv"

with open(csv_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "food",
            "pixel_area",
            "relative_area",
            "projected_cm2"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

print("\nCalibration calculations completed.")
print(f"Results saved to {csv_path}")
