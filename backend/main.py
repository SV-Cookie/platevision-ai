import os
import logging

from io import BytesIO
from pathlib import Path
from backend.segmentation import router as segmentation_router
from backend.weight_estimation import router as weight_router
from backend.nutrition_routes import router as nutrition_router

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException
)

from PIL import (
    Image,
    ImageOps,
    UnidentifiedImageError
)

from dotenv import load_dotenv

from google import genai
from google.genai import types

from pydantic import BaseModel

from starlette.concurrency import run_in_threadpool


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

# Load the existing .env file.
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = (
    os.getenv("GEMINI_API_KEY")
    or os.getenv("GOOGLE_API_KEY")
)

GEMINI_MODEL = os.getenv("GEMINI_MODEL")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

ALLOWED_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp"
}

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


# ==========================================
# 2. FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="PlateVision AI API",
    description=(
        "Backend for AI-powered food recognition "
        "and nutritional analysis."
    ),
    version="1.1.0"
)
app.include_router(segmentation_router)
app.include_router(weight_router)
app.include_router(nutrition_router)

# ==========================================
# 3. GEMINI RESPONSE STRUCTURE
# ==========================================

class FoodRecognition(BaseModel):

    foods: list[str]


# ==========================================
# 4. HEALTH CHECK
# ==========================================

@app.get("/api/health")
def health_check():

    return {
        "status": "online",
        "message": "PlateVision backend is running"
    }


# ==========================================
# 5. FOOD RECOGNITION WITH GEMINI
# ==========================================

def recognize_foods(image_bytes: bytes):

    # Ensure the API configuration exists.
    if not GEMINI_API_KEY:

        raise RuntimeError(
            "Gemini API key not found in .env"
        )

    if not GEMINI_MODEL:

        raise RuntimeError(
            "GEMINI_MODEL not configured in .env"
        )

    # Instructions for Gemini.
    prompt = """
    Analyze this photograph of a meal.

    Identify all distinct visible food items.

    Requirements:

    1. Return concise food names.

    2. Identify preparation methods when
       visually clear.

    3. Do not invent foods that are not visible.

    4. Do not estimate calories or weights.

    5. Return no more than 8 distinct food items.

    6. If no food is visible, return an empty list.
    """

    logger.info("Sending image to Gemini")

    # Create Gemini client.
    with genai.Client(
        api_key=GEMINI_API_KEY
    ) as client:

        response = client.models.generate_content(

            model=GEMINI_MODEL,

            contents=[
                prompt,

                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type="image/jpeg"
                )
            ],

            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=FoodRecognition
            )

        )

    # Read structured output.
    if response.parsed is not None:

        parsed = FoodRecognition.model_validate(
            response.parsed
        )

    elif response.text:

        parsed = FoodRecognition.model_validate_json(
            response.text
        )

    else:

        raise RuntimeError(
            "Gemini returned no food recognition data"
        )

    # Clean food labels.
    foods = []
    seen = set()

    for name in parsed.foods:

        clean_name = name.strip()

        normalized = clean_name.lower()

        if not clean_name:
            continue

        if normalized in seen:
            continue

        foods.append(clean_name)

        seen.add(normalized)

        if len(foods) >= 8:
            break

    logger.info(
        "Gemini recognized %d food items",
        len(foods)
    )

    return foods


# ==========================================
# 6. IMAGE ANALYSIS ENDPOINT
# ==========================================

@app.post("/api/analyze")
async def analyze_image(
    file: UploadFile = File(...)
):

    logger.info(
        "Image upload received: %s",
        file.filename
    )

    # --------------------------------------
    # Validate file type
    # --------------------------------------

    if file.content_type not in ALLOWED_TYPES:

        raise HTTPException(
            status_code=415,
            detail=(
                "Unsupported image format. "
                "Use JPG, PNG or WebP."
            )
        )

    # --------------------------------------
    # Read uploaded image
    # --------------------------------------

    contents = await file.read(
        MAX_UPLOAD_BYTES + 1
    )

    if len(contents) > MAX_UPLOAD_BYTES:

        raise HTTPException(
            status_code=413,
            detail="Image exceeds 10 MB limit"
        )

    # --------------------------------------
    # Validate image and convert to JPEG
    # --------------------------------------

    try:

        with Image.open(BytesIO(contents)) as source:

            # Apply EXIF rotation and convert to RGB.
            image = ImageOps.exif_transpose(
                source
            ).convert("RGB")

            # Prevent excessively large images
            # from consuming too much memory.
            if image.width * image.height > 20_000_000:

                raise HTTPException(
                    status_code=413,
                    detail="Image resolution is too large"
                )

            # Resize while preserving aspect ratio.
            image.thumbnail((1600, 1600))

            # Convert image to JPEG bytes.
            buffer = BytesIO()

            image.save(
                buffer,
                format="JPEG",
                quality=90
            )

            processed_image = buffer.getvalue()

    except HTTPException:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image"
        )

    # --------------------------------------
    # Run Gemini recognition
    # --------------------------------------

    try:

        foods = await run_in_threadpool(
            recognize_foods,
            processed_image
        )

    except Exception:

        logger.exception(
            "Gemini food recognition failed"
        )

        raise HTTPException(
            status_code=502,
            detail=(
                "Gemini food recognition failed. "
                "Check the backend terminal for details."
            )
        )

    # --------------------------------------
    # Return results to React
    # --------------------------------------

    return {
        "status": "success",

        "filename": file.filename,

        "analysis_status": "recognition_complete",

        "foods": foods,

        "food_count": len(foods),

        "message": (
            "Food recognition completed successfully"
        )
    }
