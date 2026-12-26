import torch
import numpy as np

from PIL import Image
from pathlib import Path

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


# STEP 1: Load food image
image = Image.open("test_images/rice_with_chicken_test_img.jpeg").convert("RGB")

print("Image loaded successfully")


# STEP 2: Load SAM 3 model
print("Loading SAM 3...")

model = build_sam3_image_model(
    checkpoint_path="checkpoints/sam3.pt",
    load_from_HF=False,
    bpe_path="assets/bpe_simple_vocab_16e6.txt.gz"
)

processor = Sam3Processor(model)

print("SAM 3 loaded successfully")


# STEP 3: Segment the rice
print("Analyzing food image...")

with torch.inference_mode():
    with torch.autocast("cuda", dtype=torch.bfloat16):

        state = processor.set_image(image)

        output = processor.set_text_prompt(
            state=state,
            prompt="rice"
        )


# STEP 4: Retrieve segmentation masks
masks = output["masks"]

print("Detected regions:", len(masks))


# STEP 5: Highlight detected food
if len(masks) > 0:

    combined_mask = masks.any(dim=0).squeeze()

    mask_array = combined_mask.cpu().numpy().astype(np.uint8)

    alpha = Image.fromarray(mask_array * 130)

    green = Image.new(
        "RGB",
        image.size,
        (0, 255, 0)
    )

    result = Image.composite(
        green,
        image,
        alpha
    )

    Path("outputs").mkdir(exist_ok=True)

    result.save("outputs/segmentation_result.jpg")

    print("Segmentation completed successfully")
    print("Saved to outputs/segmentation_result.jpg")

else:
    print("No rice detected.")
