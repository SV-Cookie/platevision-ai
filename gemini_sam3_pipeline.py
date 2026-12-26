import os
import re
import json

import torch
import numpy as np

from pathlib import Path
from PIL import Image

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


# ========================================
# STEP 1: CONFIGURATION
# ========================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL")

if not API_KEY or not MODEL_NAME:
    raise ValueError(
        "Check your GEMINI_API_KEY and GEMINI_MODEL in .env"
    )

# UPDATED: Your image uses .jpeg instead of .jpg
IMAGE_PATH = Path(
    "test_images/project_test_image_2.png"
)

OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(exist_ok=True)

# Check whether the image exists
if not IMAGE_PATH.exists():
    raise FileNotFoundError(
        f"Food image not found: {IMAGE_PATH}"
    )


# ========================================
# STEP 2: LOAD FOOD IMAGE
# ========================================

image = Image.open(IMAGE_PATH).convert("RGB")

print("Food image loaded successfully")


# ========================================
# STEP 3: GEMINI FOOD RECOGNITION
# ========================================

print("\nConnecting to Gemini AI...")

client = genai.Client(api_key=API_KEY)


# Define the structure of Gemini's response
class FoodList(BaseModel):
    foods: list[str]


# Instructions for Gemini
prompt = """
Identify all distinct visible food items on this plate.

Return short, specific English food names suitable
for use as image segmentation prompts.

For example:
- white rice
- grilled chicken
- broccoli
- carrots
- cabbage

Identify up to 5 food categories.

Only include visible foods.
Do not invent hidden ingredients.

Return the results in the requested JSON format.
"""


# Send image to Gemini
response = client.models.generate_content(
    model=MODEL_NAME,

    contents=[
        prompt,
        types.Part.from_bytes(
            data=IMAGE_PATH.read_bytes(),
            mime_type="image/png"
        )
    ],

    config=types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=FoodList
    )
)


# Check for empty response
if not response.text:
    raise RuntimeError(
        "Gemini returned an empty response"
    )


# Convert Gemini response into Python data
data = FoodList.model_validate_json(response.text)


# Remove repeated food labels
foods = list(
    dict.fromkeys(
        food.strip().lower()
        for food in data.foods
        if food.strip()
    )
)[:5]


print("\nGemini identified the following foods:")

for food in foods:
    print("-", food)


if not foods:
    raise RuntimeError(
        "Gemini did not identify any foods"
    )


# Save Gemini's predictions
with open(
    OUTPUT_DIR / "gemini_food_labels.json",
    "w"
) as f:

    json.dump(
        {"foods": foods},
        f,
        indent=4
    )


# ========================================
# STEP 4: LOAD SAM 3 MODEL
# ========================================

print("\nLoading SAM 3...")

model = build_sam3_image_model(
    checkpoint_path="checkpoints/sam3.pt",
    load_from_HF=False,

    # Vocabulary file we downloaded earlier
    bpe_path="assets/bpe_simple_vocab_16e6.txt.gz"
)

processor = Sam3Processor(model)

print("SAM 3 loaded successfully")


# ========================================
# STEP 5: DEFINE SEGMENTATION COLORS
# ========================================

# Different foods receive different colors

colors = [
    (0, 255, 0),      # Green
    (255, 0, 0),      # Red
    (0, 0, 255),      # Blue
    (255, 165, 0),    # Orange
    (180, 0, 255)     # Purple
]


# Create a copy of the original image
output_image = np.array(image).copy()

# Store food measurements
food_results = []


# ========================================
# STEP 6: RUN SAM 3 SEGMENTATION
# ========================================

print("\nStarting automatic food segmentation...")

with torch.inference_mode():

    with torch.autocast(
        "cuda",
        dtype=torch.bfloat16
    ):

        # Process the image once
        state = processor.set_image(image)

        # Loop through foods identified by Gemini
        for i, food in enumerate(foods):

            print(f"\nSegmenting: {food}")

            # Clear previous segmentation prompts
            processor.reset_all_prompts(state)

            # Ask SAM 3 to identify this food
            result = processor.set_text_prompt(
                state=state,
                prompt=food
            )

            masks = result["masks"]

            print(
                f"Detected regions: {len(masks)}"
            )

            # Skip foods that SAM 3 cannot locate
            if len(masks) == 0:

                print(
                    f"No segmentation found for {food}"
                )

                continue


            # ========================================
            # STEP 7: PROCESS SEGMENTATION MASK
            # ========================================

            # Combine regions belonging to the same food
            combined_mask = masks.any(dim=0).squeeze(0)

            mask_array = (
                combined_mask
                .cpu()
                .numpy()
                .astype(bool)
            )

            # Verify mask dimensions
            if mask_array.shape != output_image.shape[:2]:

                raise ValueError(
                    f"Mask shape {mask_array.shape} "
                    f"does not match image shape "
                    f"{output_image.shape[:2]}"
                )


            # ========================================
            # STEP 8: CALCULATE FOOD PIXEL AREA
            # ========================================

            pixel_area = int(
                np.count_nonzero(mask_array)
            )

            print(
                f"{food} occupies {pixel_area} pixels"
            )


            # ========================================
            # STEP 9: SAVE INDIVIDUAL FOOD MASK
            # ========================================

            # Convert food name into safe filename
            filename = re.sub(
                r"[^a-z0-9_]+",
                "_",
                food.replace(" ", "_")
            )

            mask_image = Image.fromarray(
                mask_array.astype(np.uint8) * 255
            )

            mask_filename = f"{filename}_mask.png"

            mask_image.save(
                OUTPUT_DIR / mask_filename
            )

            print(
                f"Saved mask: {mask_filename}"
            )


            # ========================================
            # STEP 10: ADD COLORED OVERLAY
            # ========================================

            color = np.array(colors[i])

            # Blend segmentation color with original image
            output_image[mask_array] = (
                0.6 * output_image[mask_array]
                + 0.4 * color
            ).astype(np.uint8)


            # ========================================
            # STEP 11: STORE NUMERICAL DATA
            # ========================================

            food_results.append({

                "food": food,

                "pixel_area": pixel_area,

                "mask_file": mask_filename

            })


# ========================================
# STEP 12: SAVE FINAL SEGMENTATION IMAGE
# ========================================

final_image = Image.fromarray(output_image)

final_image.save(
    OUTPUT_DIR / "gemini_sam3_result.jpg"
)


# ========================================
# STEP 13: SAVE FOOD AREA MEASUREMENTS
# ========================================

with open(
    OUTPUT_DIR / "food_areas.json",
    "w"
) as f:

    json.dump(
        food_results,
        f,
        indent=4
    )


# ========================================
# STEP 14: DISPLAY FINAL RESULTS
# ========================================

print("\n================================")
print("PLATEVISION AI - RESULTS")
print("================================")

print("\nFoods identified by Gemini:")

for food in foods:
    print(f" - {food}")


print("\nSAM 3 segmentation results:")

for result in food_results:

    print(
        f" - {result['food']}: "
        f"{result['pixel_area']} pixels"
    )


print("\nPipeline completed successfully!")

print("\nResults saved in outputs/")

print(" - gemini_sam3_result.jpg")
print(" - gemini_food_labels.json")
print(" - food_areas.json")
print(" - Individual food masks")
