"""USDA FoodData Central routes for PlateVision.

Save as backend/nutrition_routes.py and register the router in backend/main.py.

Auto-matching ranks non-branded USDA records by food-name similarity and only
preselects a candidate when heuristic rules permit. Every suggestion remains
editable; the experimental weight model does not estimate item-level portions.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/nutrition", tags=["USDA nutrition"])
BASE_DIR = Path(__file__).resolve().parent.parent
USDA_API_BASE = "https://api.nal.usda.gov/fdc/v1"

# Reuse the project's .env file. Do not expose the USDA key in frontend code.
try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass


class Portion(BaseModel):
    food_name: str = Field(min_length=1, max_length=120)
    fdc_id: int = Field(gt=0)
    grams: float = Field(gt=0, le=5000)


class NutritionCalculation(BaseModel):
    items: list[Portion] = Field(min_length=1, max_length=15)


class AutoMatchRequest(BaseModel):
    foods: list[str] = Field(min_length=1, max_length=15)


def _api_key() -> str:
    key = (
        os.getenv("USDA_API_KEY")
        or os.getenv("USDA_FDC_API_KEY")
        or os.getenv("FDC_API_KEY")
    )
    if not key:
        raise HTTPException(
            status_code=503,
            detail=(
                "USDA API key is not configured. Add USDA_API_KEY=your_key "
                "to the project .env file and restart FastAPI."
            ),
        )
    return key


def _usda_json(path: str, payload: dict | None = None) -> dict:
    """Make one blocking USDA request; intended to run in FastAPI's threadpool."""
    url = f"{USDA_API_BASE}{path}?{urlencode({'api_key': _api_key()})}"
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = Request(
        url,
        data=body,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    try:
        with urlopen(req, timeout=20) as response:
            result = json.load(response)
    except HTTPError as exc:
        if exc.code in (401, 403):
            raise HTTPException(status_code=502, detail="USDA rejected the API key.") from exc
        if exc.code == 404:
            raise HTTPException(status_code=404, detail="USDA food ID was not found.") from exc
        if exc.code == 429:
            raise HTTPException(
                status_code=503,
                detail="USDA request limit reached. Try again later or use a personal USDA key.",
            ) from exc
        logger.warning("USDA API returned HTTP %s", exc.code)
        raise HTTPException(status_code=502, detail=f"USDA service returned HTTP {exc.code}.") from exc
    except (URLError, TimeoutError, OSError) as exc:
        logger.warning("USDA request failed: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="Cannot reach USDA FoodData Central.") from exc
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=502, detail="USDA returned an invalid response.") from exc

    if not isinstance(result, dict):
        raise HTTPException(status_code=502, detail="USDA returned an unexpected response.")
    return result


@lru_cache(maxsize=256)
def _cached_search(query: str) -> tuple[tuple[int, str, str], ...]:
    data = _usda_json(
        "/foods/search",
        {
            "query": query,
            "pageSize": 30,
            "dataType": ["Survey (FNDDS)", "SR Legacy", "Foundation"],
        },
    )
    found = []
    seen = set()
    for food in data.get("foods", []):
        try:
            fdc_id = int(food["fdcId"])
            description = str(food["description"]).strip()
            data_type = str(food.get("dataType", "USDA"))
        except (TypeError, KeyError, ValueError):
            continue
        if not description or fdc_id in seen:
            continue
        seen.add(fdc_id)
        found.append((fdc_id, description, data_type))
        if len(found) >= 24:
            break
    return tuple(found)


@lru_cache(maxsize=512)
def _cached_food_details(fdc_id: int) -> dict:
    return _usda_json(f"/food/{fdc_id}")


def _read_nutrients(food: dict) -> dict[str, float | None]:
    """Read per-100-g edible-food nutrients from FDC full food details.

    FDC detail uses {"nutrient": {"id": ...}, "amount": ...}. The energy
    nutrient varies by data type: 1008, 2047 or 2048 (all kcal).
    A missing nutrient remains None, not an invented zero.
    """
    by_id: dict[int, float] = {}
    for item in food.get("foodNutrients", []):
        nutrient = item.get("nutrient") or {}
        if not isinstance(nutrient, dict):
            continue
        try:
            nutrient_id = int(nutrient["id"])
            amount = float(item["amount"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(amount) or amount < 0:
            continue
        if nutrient_id in (1008, 2047, 2048):
            unit = str(nutrient.get("unitName", "kcal")).lower()
            if unit not in ("kcal", "kilocalorie", "kilocalories"):
                continue
        if nutrient_id in (1003, 1004, 1005):
            unit = str(nutrient.get("unitName", "g")).lower()
            if unit not in ("g", "gram", "grams"):
                continue
        by_id[nutrient_id] = amount

    kcal = next((by_id[id_] for id_ in (1008, 2047, 2048) if id_ in by_id), None)
    return {
        "calories": kcal,
        "protein_g": by_id.get(1003),
        "carbs_g": by_id.get(1005),
        "fat_g": by_id.get(1004),
    }


def _calculate(items: list[Portion]) -> dict:
    detail_rows = []
    nutrient_keys = ("calories", "protein_g", "carbs_g", "fat_g")
    totals: dict[str, float | None] = {key: 0.0 for key in nutrient_keys}

    for item in items:
        food = _cached_food_details(item.fdc_id)
        # Search is limited to composition databases; do not assume that
        # branded serving-size nutrient data means per 100 g.
        data_type = food.get("dataType", "")
        if data_type == "Branded":
            raise HTTPException(
                status_code=422,
                detail=f"FDC {item.fdc_id} is a branded food. Please select a non-branded USDA match.",
            )
        per_100g = _read_nutrients(food)
        factor = item.grams / 100.0
        nutrients = {
            key: round(value * factor, 2) if value is not None else None
            for key, value in per_100g.items()
        }
        for key in nutrient_keys:
            if nutrients[key] is None:
                totals[key] = None
            elif totals[key] is not None:
                totals[key] += nutrients[key]
        detail_rows.append(
            {
                "food_name": item.food_name,
                "usda_description": food.get("description", "Unknown USDA food"),
                "data_type": data_type,
                "fdc_id": item.fdc_id,
                "grams": item.grams,
                "per_100g": {key: round(value, 2) if value is not None else None
                             for key, value in per_100g.items()},
                "nutrients": nutrients,
            }
        )

    return {
        "status": "success" if all(value is not None for value in totals.values()) else "partial",
        "source": "USDA FoodData Central",
        "items": detail_rows,
        "total_grams": round(sum(item.grams for item in items), 1),
        "totals": {
            key: round(value, 2) if value is not None else None
            for key, value in totals.items()
        },
        "note": (
            "Estimates use the supplied edible-food portion weights (measured, manually "
            "entered, or explicitly assumed) and selected USDA records. Missing nutrient "
            "data is shown as unavailable, not zero. The experimental dish-weight model "
            "does not determine ingredient weights."
        ),
    }


# Text matching is a heuristic, not a confidence probability. Choose conservatively
# and keep the USDA dropdown editable in the frontend.
_STOPWORDS = {
    "and", "or", "the", "with", "without", "for", "in", "of", "a", "an",
    "to", "from", "as", "prepared", "plus", "not", "added",
    # Cutting/presentation terms do not change nutrients per 100 grams.
    "sliced", "slice", "slices", "chopped", "diced", "halved", "finely",
    "thinly", "whole", "fresh",
}
_PREPARATION = {
    "raw", "grilled", "boiled", "fried", "roasted", "baked", "steamed",
    "sauteed", "dried", "cooked",
}
_PREP_ALIASES = {
    "broiled": "grilled", "broil": "grilled", "grill": "grilled",
    "roast": "roasted", "bake": "baked", "steam": "steamed",
    "saute": "sauteed", "sautéed": "sauteed", "boil": "boiled",
}
_RISKY_EXTRA = {
    "sauce", "dressing", "powder", "soup", "juice", "oil", "flavored",
    "ready", "heat", "cobbler", "jam", "canned", "pickled",
    "guacamole", "salsa", "sandwich", "pizza", "dip", "pie",
    "tea", "beverage", "chamomile", "infusion", "extract", "candy",
    "dessert", "smoothie", "spread", "filling",
    # Similarity can be high for a completely different recipe (salmon
    # salad, lomi salmon, rice noodles, rice with milk, etc.).
    "salad", "lomi", "noodle", "milk", "cream", "butter", "margarine",
    "casserole", "pudding", "pilaf", "raab", "rabe", "restaurant",
    "ingredient",
}
# When the food's head ingredient is explicit, a result containing only an
# adjective (e.g. "cherry") must not outrank the intended ingredient (tomato).
_CORE_INGREDIENTS = {
    "tomato", "potato", "onion", "steak", "chicken", "rice",
    "broccoli", "salmon", "egg", "pasta", "bread", "parsley",
    "dill", "basil", "sesame", "mozzarella", "carrot", "cucumber",
}
# Terms indicating a different food, a cultivar or a prepared dish; only penalize
# when these were NOT stated in the photographed-food label.
_EXTRA_VARIETIES = {"chinese", "romanesco", "broccolini", "roma", "green"}
_OTHER_PROTEINS = {"salmon", "tuna", "chicken", "turkey", "pork", "beef", "lamb", "shrimp", "fish"}
_AMBIGUOUS_HERB_NAMES = {
    "fresh herbs", "mixed herbs", "herbs", "fresh herb", "herb garnish",
    "mixed fresh herbs", "herb", "fresh green herbs",
}


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    tokens: set[str] = set()
    for word in words:
        word = _PREP_ALIASES.get(word, word)
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith("oes") and len(word) > 4:
            word = word[:-2]  # potatoes -> potato, tomatoes -> tomato
        elif word.endswith("s") and not word.endswith(("ss", "us")) and len(word) > 3:
            word = word[:-1]
        if word not in _STOPWORDS:
            tokens.add(word)
    return tokens


def _restaurant_name_prefix(description: str) -> bool:
    """Heuristic for unusually prominent restaurant names in FNDDS descriptions.

    We *demote* such results instead of assuming that a chain's recipe matches
    a photographed meal. This is not a comprehensive list of restaurant brands.
    """
    prefix = description.split(",", 1)[0].strip()
    return (
        "," in description
        and len(prefix.split()) >= 2
        and len(prefix) <= 45
        and prefix.upper() == prefix
        and bool(re.search(r"[A-Z]", prefix))
    )


def _rank_match(query: str, description: str, data_type: str) -> tuple[float, bool, float]:
    requested = _tokens(query)
    candidate = _tokens(description)
    if not requested or not candidate:
        return 0.0, True, 0.0

    # A cherry tomato is a variety of tomato, not a cherry fruit. If no
    # cherry-specific record is available, a generic tomato can be considered.
    cultivar_cherry = "tomato" in requested and "cherry" in requested
    if cultivar_cherry:
        requested.remove("cherry")

    required_core = requested & _CORE_INGREDIENTS
    if required_core and not required_core.issubset(candidate):
        return 0.0, True, 0.0

    overlap = len(requested & candidate)
    coverage = overlap / len(requested)
    precision = overlap / len(candidate)
    score = 0.78 * coverage + 0.22 * precision
    if cultivar_cherry:
        if "cherry" in candidate:
            score += 0.02
        # Cherry tomatoes are tomatoes, not cherry fruit. For a photo labeled
        # simply 'cherry tomatoes', prefer a plain raw tomato over a mixed dish
        # that happens to contain tomato. This is a heuristic, not food proof.
        if "raw" in candidate and "tomato" in candidate:
            score += 0.12
        if "green" in candidate:
            score -= 0.17
        if candidate & {"guacamole", "salsa", "salad", "sandwich", "soup", "sauce"}:
            score -= 0.25
        if "cooked" in candidate and "raw" not in candidate:
            score -= 0.20

    requested_prep = requested & _PREPARATION
    candidate_prep = candidate & _PREPARATION
    specific_requested = requested_prep - {"cooked"}
    specific_candidate = candidate_prep - {"cooked"}
    conflicting_prep = bool(
        ("raw" in requested and "raw" not in candidate_prep and candidate_prep)
        or ("raw" in candidate and requested_prep and "raw" not in requested_prep)
        or (specific_requested and specific_candidate
            and not (specific_requested & specific_candidate))
    )

    misleading_extra = bool((candidate & _RISKY_EXTRA) - requested)
    # Never identify ordinary cooked broccoli as Chinese broccoli, or cherry
    # tomatoes as Roma tomatoes, without that qualifier in the input label.
    unexpected_variety = (candidate & _EXTRA_VARIETIES) - requested
    if unexpected_variety:
        misleading_extra = True
    # A salad/rice dish containing chicken is not nutritionally equivalent to
    # plain salad/rice, even if the query words are present in the description.
    extra_proteins = (candidate & _OTHER_PROTEINS) - (requested & _OTHER_PROTEINS)
    # USDA often prefixes salmon/tuna with the generic word "Fish" and
    # beef-steak entries with "Beef". These aren't different ingredients.
    if "fish" in extra_proteins and (candidate & requested & {"salmon", "tuna"}):
        extra_proteins.discard("fish")
    if "beef" in extra_proteins and "steak" in requested:
        extra_proteins.discard("beef")
    if extra_proteins:
        misleading_extra = True
    if "sweet" in candidate and "sweet" not in requested:
        misleading_extra = True
    if "dried" in candidate and "dried" not in requested:
        misleading_extra = True
    restaurant_style = _restaurant_name_prefix(description)
    if conflicting_prep:
        score -= 0.50
    if misleading_extra:
        score -= 0.30
    if restaurant_style:
        score -= 0.25
    if data_type == "Survey (FNDDS)":
        score += 0.005
    return max(0.0, min(1.0, score)), conflicting_prep or misleading_extra or restaurant_style, coverage


def _fallback_queries(name: str) -> list[str]:
    """Offer simpler, ingredient-led searches when original USDA search fails.

    No exact FDC IDs are hardcoded. Results come from the live USDA database.
    """
    tokens = _tokens(name)
    if "tomato" in tokens:
        return ["tomatoes raw", "tomato raw"]
    if "onion" in tokens:
        return ["onions red raw" if "red" in tokens else "onions raw"]
    if "potato" in tokens:
        return ["potato boiled" if "boiled" in tokens else "potatoes"]
    if "steak" in tokens:
        return ["beef steak grilled" if "grilled" in tokens else "beef steak"]
    if "broccoli" in tokens:
        return ["broccoli fresh cooked no added fat", "broccoli boiled"] if "cooked" in tokens else ["broccoli raw"]
    if "egg" in tokens:
        return ["egg whole cooked fried", "egg fried"] if "fried" in tokens else ["eggs cooked"]
    if "parsley" in tokens:
        return ["parsley fresh", "parsley raw"]
    if "dill" in tokens:
        return ["dill fresh", "dill weed fresh"]
    if "basil" in tokens:
        return ["basil fresh"]
    if "pasta" in tokens:
        return ["pasta cooked", "macaroni cooked"]
    if "bread" in tokens:
        return ["bread whole wheat toasted"] if "wheat" in tokens else ["bread toasted"]
    # Last-resort query: omit cooking/cutting terms when the original
    # phrase yields no reasonably relevant candidate.
    simpler = " ".join(
        word for word in name.lower().split()
        if (_tokens(word) and _tokens(word).isdisjoint(_PREPARATION))
    )
    return [simpler] if len(simpler) >= 2 and simpler != name.lower() else []


# These aliases apply to a few common *descriptions* rather than arbitrary foods.
# They enable ingredient-led USDA lookup but do not assert that sauces, oils,
# dressings, or seasonings have been fully accounted for.
_SEARCH_ALIASES = {
    "boiled potatoes with dill": "boiled potatoes",
    "boiled potato with dill": "boiled potatoes",
    "green salad": "mixed salad greens raw",
    "mixed green salad": "mixed salad greens raw",
    "lettuce salad": "mixed salad greens raw",
    "dill garnish": "dill fresh",
    "fresh dill": "dill fresh",
    "parsley garnish": "parsley fresh",
    "fresh parsley": "parsley fresh",
    "fresh basil": "basil fresh",
    "cooked broccoli": "broccoli cooked",
    "fried eggs": "eggs cooked fried",
    "scrambled eggs": "eggs cooked scrambled",
    "penne pasta": "pasta cooked",
    "cooked penne pasta": "pasta cooked",
    "red onion slices": "onions red raw",
}


def _lookup_name(food_name: str) -> str:
    normalized = " ".join(food_name.lower().split())
    return _SEARCH_ALIASES.get(normalized, normalized)


def _auto_match_one(food_name: str) -> dict:
    name = " ".join(food_name.split())
    if not 2 <= len(name) <= 120:
        return {
            "food_name": name,
            "status": "review_required",
            "selected_fdc_id": None,
            "matches": [],
            "reason": "Enter a valid food name (2–120 characters).",
        }

    lookup_name = _lookup_name(name)
    # The image label 'fresh herbs' doesn't specify a species. Selecting
    # chamomile tea, parsley or basil automatically would be an invention.
    # We request identification rather than quietly including the wrong USDA
    # nutrient record.
    if name.lower() in _AMBIGUOUS_HERB_NAMES:
        return {
            "food_name": name,
            "status": "review_required",
            "selected_fdc_id": None,
            "matches": [],
            "reason": "Herb type is unspecified. Rename this food to parsley, basil, dill, etc., then search USDA; do not match it to herbal tea.",
        }

    try:
        matches = list(_cached_search(lookup_name))
        # Search a simpler ingredient-led query if the original returned
        # no genuinely relevant candidate (not merely because it returned data).
        initial_ranking = [
            _rank_match(lookup_name, description, dtype)
            for _, description, dtype in matches
        ]
        best_safe_score = max(
            (score for score, risky, _ in initial_ranking if not risky),
            default=0.0,
        )
        if best_safe_score < 0.75:
            seen = {fdc_id for fdc_id, _, _ in matches}
            for fallback in _fallback_queries(lookup_name):
                if fallback.lower() == lookup_name:
                    continue
                for record in _cached_search(fallback.lower()):
                    if record[0] not in seen:
                        matches.append(record)
                        seen.add(record[0])
                # One high-quality fallback is enough to avoid many API calls.
                if any(
                    not risky and score >= 0.80
                    for score, risky, _ in (
                        _rank_match(lookup_name, desc, dtype)
                        for _, desc, dtype in matches
                    )
                ):
                    break
        # The vague label "salmon" may yield salmon salad or raw fish. Also
        # offer cooked alternatives, but do not select a cooking method without
        # user confirmation.
        if lookup_name == "salmon":
            seen = {fdc_id for fdc_id, _, _ in matches}
            for record in _cached_search("salmon cooked"):
                if record[0] not in seen:
                    matches.append(record)
                    seen.add(record[0])
        # Generic visual food labels often lack preparation details. For these
        # two explicit names, make sure the reference USDA candidate is
        # available to rank even when the first USDA search omits it. The
        # default assumes plain cooked food; the response labels this assumption.
        reference_searches = {
            "white rice": ("Rice, white, cooked, no added fat", "rice white cooked no added fat"),
            "broccoli": ("Broccoli, NS as to form, cooked", "broccoli cooked"),
        }
        if name.lower() in reference_searches:
            desired_description, extra_search = reference_searches[name.lower()]
            if not any(desc.casefold() == desired_description.casefold()
                       for _, desc, _ in matches):
                seen = {fdc_id for fdc_id, _, _ in matches}
                for record in _cached_search(extra_search):
                    if record[0] not in seen:
                        matches.append(record)
                        seen.add(record[0])
    except HTTPException as exc:
        logger.warning("Auto-match for %r failed: %s", name, exc.status_code)
        return {
            "food_name": name,
            "status": "error",
            "selected_fdc_id": None,
            "matches": [],
            "reason": str(exc.detail),
        }

    ranked = []
    for fdc_id, description, data_type in matches:
        score, risky, coverage = _rank_match(lookup_name, description, data_type)
        if score <= 0.01:
            continue  # e.g. a cherry dessert for a cherry tomato query
        ranked.append({
            "fdc_id": fdc_id,
            "description": description,
            "data_type": data_type,
            "match_score": round(score, 3),
            "_score": score,
            "_risky": risky,
            "_coverage": coverage,
        })
    # Ingredient identity takes precedence over raw text similarity.
    # Keep risky candidates available for review, but never let an unrelated
    # composite recipe beat a clean generic record simply because of ties.
    ranked.sort(key=lambda entry: (entry["_risky"], -entry["_score"], entry["fdc_id"]))

    selected = None
    if ranked:
        first = ranked[0]
        margin = first["_score"] - (ranked[1]["_score"] if len(ranked) > 1 else 0)
        # Clear ingredient + preparation match; close alternatives stay for review.
        # "NFS" means "not further specified" and suits a generic request.
        generic_nfs = "nfs" in _tokens(first["description"])
        min_margin = 0.03 if generic_nfs else 0.065
        if (first["_score"] >= 0.80 and first["_coverage"] == 1
                and not first["_risky"] and margin >= min_margin):
            selected = first["fdc_id"]

    # Name-specific GENERIC suggestions for descriptions with many near-ties.
    # These are fetched USDA records, NOT invented FDC IDs. A close second
    # result can be a different rice variety or broccoli recipe, so the usual
    # score margin is overly conservative for these two generic queries.
    # Preserve review for any preparation not explicitly covered here.
    generic_descriptions = {
        "cooked rice": ("Rice, cooked, NFS",),
        "white rice": ("Rice, white, cooked, no added fat",),
        "cooked broccoli": ("Broccoli, NS as to form, cooked",),
        "broccoli": ("Broccoli, NS as to form, cooked",),
    }
    requested_generic = generic_descriptions.get(name.lower())
    if requested_generic:
        for wanted in requested_generic:
            chosen = next(
                (
                    option for option in ranked
                    if option["description"].casefold() == wanted.casefold()
                    and not option["_risky"]
                    and option["_coverage"] == 1.0
                    and option["_score"] >= 0.80
                ),
                None,
            )
            if chosen is not None:
                selected = chosen["fdc_id"]
                break

    # Distinct steak cuts have very different fat contents. Salmon without a
    # preparation label is likewise ambiguous (raw, grilled, smoked, etc.).
    # Offer safe-ranked candidates, but require a human to confirm the record.
    query_tokens = _tokens(lookup_name)
    if "steak" in query_tokens or query_tokens == {"salmon"}:
        selected = None

    for item in ranked:
        item.pop("_score")
        item.pop("_risky")
        item.pop("_coverage")

    alias_note = (
        f"For matching, interpreted {name!r} as {lookup_name!r}. "
        "Check dressing, herbs, oils, and other additions separately. "
        if lookup_name != name.lower() else ""
    )

    # Plain "broccoli" does not establish raw vs cooked; "white rice"
    # assumes a cooked, unseasoned side. These auto-selected records are
    # deliberately identified as provisional interpretations of the photo.
    if selected is not None and name.lower() in ("broccoli", "white rice"):
        alias_note += (
            "Assumed plain cooked broccoli; check raw vs cooked, oil and sauces. "
            if name.lower() == "broccoli" else
            "Assumed cooked white rice without added fat; check oil and sauces. "
        )

    return {
        "food_name": name,
        "status": "auto_selected" if selected is not None else "review_required",
        "selected_fdc_id": selected,
        "matches": ranked[:12],
        "reason": alias_note + (
            "Suggested record selected; verify preparation and ingredients."
            if selected is not None
            else "Several plausible USDA records or no sufficiently clear match. Please review."
            if ranked else "No relevant USDA matches found; try another food name."
        ),
    }


def _auto_match_many(names: list[str]) -> dict:
    # Ensure missing credentials fail clearly before worker threads start.
    _api_key()
    with ThreadPoolExecutor(max_workers=4) as executor:
        matched = list(executor.map(_auto_match_one, names))
    return {
        "status": "success" if all(m["status"] != "error" for m in matched) else "partial",
        "results": matched,
        "note": (
            "Automatic selections are unverified text matches, not guaranteed identifications. "
            "Confirm ingredient and cooking method; use a measured or explicitly estimated edible portion mass."
        ),
    }


@router.post("/auto-match")
async def auto_match_nutrition(request: AutoMatchRequest):
    if any(not isinstance(name, str) or not 2 <= len(name.strip()) <= 120
           for name in request.foods):
        raise HTTPException(status_code=422, detail="Food names must contain 2–120 characters.")
    return await run_in_threadpool(_auto_match_many, request.foods)


@router.get("/search")
async def search_nutrition(query: str = Query(min_length=2, max_length=120)):
    normalized = " ".join(query.split())
    if len(normalized) < 2:
        raise HTTPException(status_code=422, detail="Enter a food name to search.")
    found = await run_in_threadpool(_cached_search, normalized.lower())
    return {
        "query": normalized,
        "matches": [
            {"fdc_id": id_, "description": description, "data_type": data_type}
            for id_, description, data_type in found
        ],
    }


@router.post("/calculate")
async def calculate_nutrition(request: NutritionCalculation):
    return await run_in_threadpool(_calculate, request.items)
