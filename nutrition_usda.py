
import argparse
import json
import os

from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import HTTPError

from dotenv import load_dotenv


load_dotenv()

API_KEY = os.getenv("FDC_API_KEY", "DEMO_KEY")
BASE_URL = "https://api.nal.usda.gov/fdc/v1"


def get_json(endpoint, params=None):
    parameters = {
        "api_key": API_KEY,
        **(params or {})
    }

    url = (
        BASE_URL
        + endpoint
        + "?"
        + urlencode(parameters)
    )

    try:
        with urlopen(url, timeout=25) as response:
            return json.load(response)

    except HTTPError as error:
        if error.code == 429:
            raise RuntimeError(
                "USDA API rate limit reached."
            ) from error
        raise


def search_food(query):
    data = get_json(
        "/foods/search",
        {
            "query": query,
            "pageSize": 8
        }
    )

    foods = data.get("foods", [])

    if not foods:
        print("No matching foods found.")
        return

    print("\nUSDA FOOD SEARCH RESULTS\n")

    for food in foods:
        print(
            f"ID: {food['fdcId']} | "
            f"{food['description']} | "
            f"{food.get('dataType', 'Unknown')}"
        )

    print(
        "\nSelect the ID matching the "
        "actual food and preparation method."
    )


def get_nutrient(nutrients, identifiers, unit):
    for nutrient_id in identifiers:
        for item in nutrients:
            nutrient = item.get("nutrient", {})

            if (
                nutrient.get("id") == nutrient_id
                and nutrient.get(
                    "unitName", ""
                ).lower() == unit.lower()
                and item.get("amount") is not None
            ):
                return float(item["amount"])

    return None


def calculate_nutrition(fdc_id, weight_g):
    if weight_g <= 0:
        raise ValueError("Weight must be positive.")

    food = get_json(f"/food/{fdc_id}")

    nutrients = food.get("foodNutrients", [])

    # Standard USDA nutrient identifiers.
    # Different datasets can use different
    # energy identifiers.
    nutrient_map = {
        "Calories": ([1008, 2047, 2048], "KCAL"),
        "Protein": ([1003], "G"),
        "Carbohydrates": ([1005], "G"),
        "Fat": ([1004], "G")
    }

    multiplier = weight_g / 100.0

    print("\n=== NUTRITION RESULTS ===")
    print("Food:", food.get("description", "Unknown"))
    print("FDC ID:", fdc_id)
    print(f"Weight: {weight_g:.1f} g")

    results = {}

    for name, (ids, unit) in nutrient_map.items():
        per_100g = get_nutrient(
            nutrients, ids, unit
        )

        if per_100g is None:
            results[name] = None
            print(f"{name}: Unavailable")
            continue

        value = per_100g * multiplier
        results[name] = round(value, 2)

        suffix = "kcal" if name == "Calories" else "g"

        print(f"{name}: {value:.2f} {suffix}")

    return results


def main():
    parser = argparse.ArgumentParser()

    subparsers = parser.add_subparsers(
        dest="command", required=True
    )

    search_parser = subparsers.add_parser("search")
    search_parser.add_argument("query")

    calc_parser = subparsers.add_parser("calculate")
    calc_parser.add_argument("fdc_id", type=int)
    calc_parser.add_argument("weight_g", type=float)

    args = parser.parse_args()

    if args.command == "search":
        search_food(args.query)

    elif args.command == "calculate":
        calculate_nutrition(
            args.fdc_id, args.weight_g
        )


if __name__ == "__main__":
    main()
