# PlateVision AI

I started PlateVision because I wanted to see if I could take a photo of a meal and get a useful estimate of its calories and macros, without having to search for every ingredient myself.

My original plan was pretty simple: identify the foods, segment them, estimate how much of each one is on the plate, then use that to calculate the nutrition. Food recognition and segmentation worked reasonably well, but estimating weight from one image turned out to be the hardest part. I ended up spending a lot of the project comparing models and figuring out why some results looked better than they really were.

PlateVision uses **Gemini** for food recognition, **SAM 3** for segmentation, **USDA FoodData Central** for nutrition data, **FastAPI** for the backend, and **React + TypeScript** for the interface.

> **Current status:** It's a working local prototype, not a food scale or a validated nutrition-measurement tool. Photo-based weights are rough suggestions, and the user can correct both the weights and USDA matches.

## What it does

After uploading a photo, the app:

1. Uses Gemini to identify the foods it can see.
2. Uses SAM 3 to highlight food regions in the image.
3. Searches USDA FoodData Central and suggests nutrition records for the recognized foods.
4. Suggests editable portion weights based on visible food area and approximate plate/food assumptions. If a food isn't segmented, an optional example serving-size fallback can be used instead.
5. Calculates calories, protein, carbohydrates and fat from the selected USDA records and weights.

The results are marked as **partial** when some recognized foods are missing a match or weight. Even when every listed food is included, the app can still miss things like oil, sauces or hidden ingredients.

There are still cases where I have to confirm the food or weight manually. For example, an image might show salmon without making it clear whether it was grilled, baked or fried. I prefer leaving that for review instead of choosing an incorrect record automatically.

## A look at the dashboard

I tested the app with a pasta dish containing penne, cherry tomatoes, mozzarella and herbs. These are screenshots from the working local prototype, not idealised mock-ups.

**1. Food recognition** — Gemini returns a list of foods it identifies from the uploaded photograph. Some labels can overlap (in this example, it listed both *fresh basil* and *herbs*), so the user should review the list.

![PlateVision food recognition showing the pasta photograph and detected ingredients](docs/screenshots/food-recognition.png)

**2. SAM 3 segmentation** — The coloured regions show where SAM 3 found food. It found several toppings here, but **did not produce a usable mask for the penne pasta**. This is one of the limitations I ran into with mixed meals.

![PlateVision SAM 3 segmentation overlays on the pasta dish](docs/screenshots/segmentation.png)

**3. Nutrition calculation** — Once USDA records and portion weights are selected, the app calculates calories and macros. These are **estimates**, not measured nutritional values. In this example, the generic *herbs* label was matched to rosemary, which also shows why reviewing USDA matches is important.

![PlateVision nutrition summary, estimated macros, and food-by-food USDA records](docs/screenshots/nutrition-results.png)

## How the app is set up

```text
React + TypeScript + Vite
         |
         v
    FastAPI backend
      |-- /api/analyze              -> Gemini food recognition
      |-- /api/segment              -> SAM 3 segmentation
      |-- /api/weight               -> Experimental total-dish Ridge model
      |-- /api/nutrition/auto-match -> USDA matching suggestions
      |-- /api/nutrition/search     -> USDA record search
      `-- /api/nutrition/calculate  -> Calories and macros
```

The `/api/weight` model is separate from the portion suggestions in the dashboard. It predicts **total dish weight**, not individual food weights, and can reject some photographs that are outside the brightness range it saw during training.

## Running PlateVision locally

I developed the project on **Windows using WSL2 Ubuntu**, with **Python 3.12**, an **NVIDIA CUDA GPU**, and **Node.js/npm**.

This repo doesn't include the NutritionVerse dataset, SAM 3 checkpoint, installed packages or my saved experimental models. The upstream SAM 3 package and checkpoint must be obtained separately. A fresh clone will need some setup before everything runs.

1. Clone the repository and create a Python virtual environment in the project root.
2. Install the Python packages and the upstream SAM 3 package. `ml_constraints.txt` records versions used for the ML environment, but it is **not a full dependency installer**.
3. Obtain the SAM 3 checkpoint separately and configure the paths used by the backend and experiment scripts.
4. Copy `.env.example` to `.env` and add your own Gemini and USDA API keys. Do **not** commit `.env`.
5. In a terminal at the project root, start FastAPI:

   ```bash
   source .venv/bin/activate
   python -m uvicorn backend.main:app --reload --port 8000
   ```

6. In another terminal, start React:

   ```bash
   cd frontend
   npm ci
   npm run dev
   ```

7. Open **http://localhost:5173**.

To reproduce the training experiments, you'll also need the NutritionVerse files and feature-generation steps described by the research scripts.

## The ML experiments

I didn't want PlateVision to be just a frontend connected to APIs, so I also trained and evaluated models to estimate food weight using NutritionVerse. I kept all images of the same dish in the same train/validation/test split so that photos of one meal wouldn't leak across splits.

| Experiment | Result | What I found |
|---|---|---|
| Total-dish Ridge model using RGB, SAM 3 and plate features | **156.90 g test MAE**, 34 dishes | It worked better than the earlier baselines in that experiment, but failed on some unfamiliar photos. One bright-background upload produced a negative weight. |
| Extra Trees ingredient model using **human COCO masks** | **1.46 g test MAE**, 98 dish–food targets | Looked extremely accurate, but the dataset contains repeated standard-sized portions and the masks were human annotations. |
| Simple food-category × object-count baseline | **0.76 g exploratory test MAE** | Helped explain why the COCO results were so low: many food pieces have almost fixed recorded weights. This comparison was done after examining the test results. |
| COCO-trained model tested with automatic SAM 3 masks | **13.19 g validation MAE** on 14 detected foods; **6/20** undetected | The model was much less reliable once SAM 3 had to find the food itself. |
| Small model trained using SAM 3 masks | **105.08 g validation MAE**, compared with **79.29 g** for a category-median baseline | Retraining with SAM 3 features didn't improve the result in this small experiment; only **14/23** validation targets were detected. |

A big takeaway was that **a low test error doesn't automatically mean the model will work on a random photo**. SAM 3 sometimes counts one tofu stack as multiple pieces, misses foods entirely, or includes a similar-looking food in the wrong mask. A photo also doesn't tell us the actual thickness or density of the food.

Because of that, I **didn't deploy the ingredient-weight ML model** as an automatic measurement system. Instead, the dashboard uses an **experimental image-based heuristic** with editable weights. That makes the limitations clearer and keeps the application usable.

More details are in [the model evaluation notes](docs/model_evaluation.md). The results above use different datasets and evaluation conditions, so they shouldn't be treated as one end-to-end accuracy number.

## Main files

- `backend/` — API routes for Gemini, SAM 3, nutrition and the experimental weight model.
- `frontend/` — React dashboard, segmentation overlay and nutrition interface.
- `prepare_nutritionverse.py`, `train_baseline.py`, `train_sam3_ablation.py` — initial dataset preparation and dish-weight experiments.
- `PlateVision_*.py` and `batch_sam3_features.py` — ingredient labels, masks and portion-estimation experiments.
- `docs/model_evaluation.md` — experiment results and the limitations I found.
- `ml_constraints.txt` — ML dependency version constraints.

Large training files, model checkpoints, local output, installed environments and API keys are excluded from Git.

## What I'd like to improve

The main thing I'd work on next is testing the whole system against meals with **actually measured ingredient weights**. I'd also like to improve food segmentation for mixed plates, support more camera angles and plate sizes, and make USDA matching less dependent on manual corrections.

For now, PlateVision shows how food recognition, segmentation, nutrition lookup and a usable frontend can work together, as well as why estimating food mass from a single photo is still a difficult problem.
