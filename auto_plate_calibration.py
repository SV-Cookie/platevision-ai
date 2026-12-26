import json
import csv

import cv2
import torch
import numpy as np

from PIL import Image
from pathlib import Path

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


# ==========================================
# STEP 1: CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

IMAGE_PATH = (
    BASE_DIR / "test_images/project_test_image_2.png"
)

OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

CHECKPOINT_PATH = BASE_DIR / "checkpoints/sam3.pt"

BPE_PATH = (
    BASE_DIR / "assets/bpe_simple_vocab_16e6.txt.gz"
)

# Different descriptions improve our chances
# of identifying the plate correctly.
PLATE_PROMPTS = [
    "dinner plate",
    "round white plate",
    "ceramic plate"
]


# ==========================================
# STEP 2: LOAD IMAGE
# ==========================================

print("Loading food image...")

image = Image.open(IMAGE_PATH).convert("RGB")

image_array = np.array(image)

height, width = image_array.shape[:2]

image_area = height * width

print(f"Image dimensions: {width} x {height}")


# ==========================================
# STEP 3: LOAD SAM 3
# ==========================================

print("\nLoading SAM 3...")

model = build_sam3_image_model(
    checkpoint_path=str(CHECKPOINT_PATH),
    load_from_HF=False,
    bpe_path=str(BPE_PATH)
)

processor = Sam3Processor(model)

print("SAM 3 loaded successfully")


# ==========================================
# STEP 4: IDENTIFY PLATE
# ==========================================

print("\nDetecting plate...")

candidates = []

with torch.inference_mode():

    with torch.autocast(
        "cuda",
        dtype=torch.bfloat16
    ):

        # Process image only once
        state = processor.set_image(image)

        for prompt in PLATE_PROMPTS:

            print(f"\nTrying prompt: {prompt}")

            processor.reset_all_prompts(state)

            result = processor.set_text_prompt(
                state=state,
                prompt=prompt
            )

            masks = result["masks"]

            print(f"Detected regions: {len(masks)}")

            for mask_tensor in masks:

                mask = (
                    mask_tensor
                    .detach()
                    .cpu()
                    .numpy()
                    .squeeze()
                ) > 0.5

                if mask.shape != (height, width):
                    continue

                # Reject masks covering almost
                # nothing or nearly everything.
                raw_fraction = np.mean(mask)

                if not 0.08 < raw_fraction < 0.80:
                    continue

                mask_uint8 = (
                    mask.astype(np.uint8) * 255
                )

                # Find outer object contours.
                contours, _ = cv2.findContours(
                    mask_uint8,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                if not contours:
                    continue

                # Select largest contour.
                contour = max(
                    contours,
                    key=cv2.contourArea
                )

                if cv2.contourArea(contour) < (
                    0.07 * image_area
                ):
                    continue

                # Create convex hull to approximate
                # the plate boundary even when food
                # obscures parts of the plate.
                hull = cv2.convexHull(contour)

                if len(hull) < 5:
                    continue

                # Fit ellipse to plate boundary.
                ellipse = cv2.fitEllipse(hull)

                (cx, cy), (axis1, axis2), angle = ellipse

                major_axis = max(axis1, axis2)
                minor_axis = min(axis1, axis2)

                if minor_axis <= 0:
                    continue

                aspect_ratio = major_axis / minor_axis

                # Reject highly elongated objects.
                if aspect_ratio > 1.4:
                    continue

                # Reject implausibly small plates.
                estimated_area = (
                    np.pi * axis1 * axis2 / 4
                )

                area_fraction = (
                    estimated_area / image_area
                )

                if not 0.15 < area_fraction < 0.80:
                    continue

                # Prefer objects near image center.
                center_distance = np.hypot(
                    cx - width / 2,
                    cy - height / 2
                )

                normalized_distance = (
                    center_distance / min(width, height)
                )

                if normalized_distance > 0.30:
                    continue

                # Score plausible plate candidates.
                # These are geometric heuristics,
                # not model confidence probabilities.
                score = (
                    area_fraction
                    - 0.25 * normalized_distance
                    - 0.30 * (aspect_ratio - 1)
                )

                candidates.append({
                    "prompt": prompt,
                    "ellipse": ellipse,
                    "mask": mask,
                    "score": score
                })


# ==========================================
# STEP 5: SELECT BEST PLATE CANDIDATE
# ==========================================

if not candidates:

    raise RuntimeError(
        "SAM 3 could not identify a plausible plate. "
        "Try inspecting the plate masks or using "
        "a clearer image."
    )

best = max(
    candidates,
    key=lambda candidate: candidate["score"]
)

ellipse = best["ellipse"]

print("\nBest plate prompt:", best["prompt"])

print("Plate candidate score:", best["score"])


# ==========================================
# STEP 6: CREATE PLATE MASK
# ==========================================

plate_mask = np.zeros(
    (height, width),
    dtype=np.uint8
)

# Draw a filled ellipse representing the plate.
cv2.ellipse(
    plate_mask,
    ellipse,
    255,
    thickness=-1
)

plate_pixels = int(
    np.count_nonzero(plate_mask)
)

print("Estimated plate pixels:", plate_pixels)


# ==========================================
# STEP 7: CREATE VISUALIZATION
# ==========================================

preview = image_array.copy()

# Draw detected plate boundary in red.
cv2.ellipse(
    preview,
    ellipse,
    (255, 0, 0),
    thickness=3
)

# Mark ellipse center.
center = ellipse[0]

cv2.circle(
    preview,
    (int(center[0]), int(center[1])),
    5,
    (0, 255, 0),
    thickness=-1
)

Image.fromarray(preview).save(
    OUTPUT_DIR / "automatic_plate_detection.png"
)

Image.fromarray(plate_mask).save(
    OUTPUT_DIR / "automatic_plate_mask.png"
)

# Save original SAM 3 mask for comparison.
Image.fromarray(
    best["mask"].astype(np.uint8) * 255
).save(
    OUTPUT_DIR / "raw_sam3_plate_mask.png"
)

print("\nPlate detection images saved.")


# ==========================================
# STEP 8: LOAD EXISTING FOOD MASKS
# ==========================================

food_data_path = OUTPUT_DIR / "food_areas.json"

if not food_data_path.exists():

    raise FileNotFoundError(
        "food_areas.json not found. "
        "Run Gemini + SAM 3 food segmentation first."
    )

with open(food_data_path) as file:
    food_data = json.load(file)

food_masks = []

for food in food_data:

    mask_path = OUTPUT_DIR / food["mask_file"]

    food_mask = (
        np.array(
            Image.open(mask_path).convert("L")
        ) > 127
    )

    if food_mask.shape != (height, width):

        raise ValueError(
            f"Mask dimensions incorrect: {mask_path}. "
            "Regenerate food masks for this image."
        )

    # Restrict food measurements to plate.
    food_mask = food_mask & (plate_mask > 0)

    food_masks.append(food_mask)


# ==========================================
# STEP 9: CALCULATE NORMALIZED AREAS
# ==========================================

if not food_masks:
    raise RuntimeError("No food masks available.")

# Identify pixels claimed by multiple foods.
claims = np.stack(food_masks).sum(axis=0)

overlap_pixels = int(
    np.count_nonzero(claims > 1)
)

print("\nOverlapping food pixels:", overlap_pixels)

measurements = []

for food, mask in zip(food_data, food_masks):

    # Exclude ambiguous overlapping pixels.
    exclusive_mask = mask & (claims == 1)

    food_pixels = int(
        np.count_nonzero(exclusive_mask)
    )

    relative_area = (
        food_pixels / plate_pixels
    )

    measurements.append({
        "food": food["food"],
        "pixel_area": food_pixels,
        "relative_area": relative_area
    })

    print(
        f"{food['food']}: "
        f"{relative_area:.2%} of plate"
    )


# ==========================================
# STEP 10: SAVE RESULTS
# ==========================================

csv_path = (
    OUTPUT_DIR / "normalized_food_areas.csv"
)

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "food",
            "pixel_area",
            "relative_area"
        ]
    )

    writer.writeheader()

    writer.writerows(measurements)


print("\n===================================")
print("AUTOMATIC CALIBRATION COMPLETED")
print("===================================")

print("\nOutputs saved:")
print("- automatic_plate_detection.png")
print("- automatic_plate_mask.png")
print("- raw_sam3_plate_mask.png")
print("- normalized_food_areas.csv")
