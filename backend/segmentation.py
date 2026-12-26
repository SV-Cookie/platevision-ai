"""SAM 3 image segmentation API router for PlateVision.

Save as backend/segmentation.py. Import and register router in backend/main.py.
This endpoint adds food-mask overlays without changing the existing Gemini endpoint.
"""

import base64
import json
import logging
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import torch
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

router = APIRouter(prefix="/api", tags=["segmentation"])
logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent.parent
MAX_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
SAM_LOCK = Lock()  # The processor's image/prompt state must not be shared concurrently.
COLORS = [
    (255, 105, 97),
    (74, 144, 226),
    (65, 190, 142),
    (253, 181, 68),
    (167, 117, 217),
    (44, 190, 205),
    (239, 122, 184),
    (157, 171, 88),
]


@lru_cache(maxsize=1)
def get_sam_processor():
    """Load SAM 3 only on the first segmentation request."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the current Python environment")
    checkpoint = BASE_DIR / "checkpoints" / "sam3.pt"
    bpe_path = BASE_DIR / "assets" / "bpe_simple_vocab_16e6.txt.gz"
    for path in (checkpoint, bpe_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required SAM 3 file not found: {path}")

    logger.info("Loading SAM 3 checkpoint once...")
    model = build_sam3_image_model(
        checkpoint_path=str(checkpoint),
        load_from_HF=False,
        bpe_path=str(bpe_path),
    )
    return Sam3Processor(model)


def predict_overlay(image: Image.Image, foods: list[str]) -> dict:
    """Segment distinct named foods, return colored overlay and measured areas."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    height, width = rgb.shape[:2]
    overlay = rgb.copy()
    food_regions = []

    with SAM_LOCK:
        processor = get_sam_processor()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = processor.set_image(image)
            for index, food in enumerate(foods):
                processor.reset_all_prompts(state)
                result = processor.set_text_prompt(state=state, prompt=food)
                union = np.zeros((height, width), dtype=bool)
                instances = 0

                for tensor in result.get("masks", []):
                    mask = tensor.detach().float().cpu().numpy().squeeze()
                    if mask.ndim != 2 or mask.shape != (height, width):
                        continue
                    binary = mask > 0.5
                    fraction = float(binary.mean())
                    # Reject near-empty masks and obvious full-frame detections.
                    if 0.001 <= fraction <= 0.80:
                        union |= binary
                        instances += 1

                mask_pixels = int(union.sum())
                color = COLORS[index % len(COLORS)]
                if mask_pixels:
                    tint = np.asarray(color, dtype=np.float32)
                    overlay[union] = (
                        overlay[union].astype(np.float32) * 0.55 + tint * 0.45
                    ).astype(np.uint8)
                    contours, _ = cv2.findContours(
                        union.astype(np.uint8),
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE,
                    )
                    cv2.drawContours(overlay, contours, -1, color, 2)

                food_regions.append({
                    "food": food,
                    "detected": bool(mask_pixels),
                    "instances": instances,
                    "mask_pixels": mask_pixels,
                    "image_area_ratio": round(mask_pixels / (height * width), 5),
                    "color_rgb": list(color),
                })

    buffer = BytesIO()
    Image.fromarray(overlay).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {
        "status": "success",
        "segmentation_status": "complete",
        "overlay_data_url": f"data:image/png;base64,{encoded}",
        "width": width,
        "height": height,
        "regions": food_regions,
        "note": "Regions are approximate, may overlap, and are not measurements of mass.",
    }


@router.post("/segment")
async def segment_image(file: UploadFile = File(...), foods: str = Form(...)):
    """Accept an uploaded meal image and a JSON array of Gemini food labels."""
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Use a JPG, PNG, or WebP image")
    payload = await file.read(MAX_BYTES + 1)
    if len(payload) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB")

    try:
        labels = json.loads(foods)
        if not isinstance(labels, list) or not (1 <= len(labels) <= 8):
            raise ValueError("Expected between 1 and 8 foods")
        if any(not isinstance(x, str) or not x.strip() for x in labels):
            raise ValueError("Each food must be a nonempty string")
        labels = [x.strip()[:100] for x in labels]
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid foods JSON: {exc}") from exc

    try:
        with Image.open(BytesIO(payload)) as source:
            if source.width * source.height > 20_000_000:
                raise HTTPException(status_code=413, detail="Image resolution is too large")
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((1024, 1024))
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="Invalid image") from exc

    try:
        return await run_in_threadpool(predict_overlay, image, labels)
    except Exception as exc:
        logger.exception("SAM 3 segmentation failed")
        raise HTTPException(status_code=500, detail="SAM 3 segmentation failed; inspect backend logs") from exc
