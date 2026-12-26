# Model evaluation — what I tested and what happened

These are the results from the weight-estimation experiments I ran while building PlateVision. I wanted to keep the experiments separate from the actual nutrition dashboard, because the training results don't necessarily describe what happens when someone uploads a new meal photo.

## Data and evaluation setup

My processed NutritionVerse dataset contained **889 images** from **225 dishes** with ingredient-level weight labels. The original metadata had up to seven ingredient entries for each dish, and some foods appeared more than once on the same plate. I combined repeated entries when evaluating a dish–food category.

I split the data by **dish**, not by image. That matters because the same physical meal could have several photos, and putting those photos in both training and testing would make the results misleading.

I also found that NutritionVerse uses fairly standardized portions. For example, the audit found lamb-shank weight fixed at **201 g** for 32 dishes and chicken wings at multiples of **43 g**. That made some weight-prediction tasks much easier than they would be with arbitrary home-cooked portions.

## 1. Total-dish Ridge regression

I first trained a model to estimate the **whole dish's weight** using RGB statistics, SAM 3 food masks and plate features. It achieved **156.90 g MAE** on **34 held-out dishes**.

However, it returned **−730.995 g** when I uploaded a bright-background photograph. The image's `bright_fraction` was **0.6297**, compared with a maximum of **0.1099** in the 157 training images I checked. Brightness contributed around **−1,149 g** to that prediction.

I added a basic guard to reject images beyond the observed brightness range. It prevents that specific failure but is **not** a general reliability or out-of-distribution test.

## 2. Ingredient weights using COCO annotations

Next, I found measured ingredient weights in the original NutritionVerse metadata and matched them with the COCO food segmentation annotations.

- Extra Trees using food category and COCO mask features: **2.22 g validation MAE**, **1.46 g test MAE** across **98 dish–food targets** from 34 test dishes.
- A category × annotated-object-count baseline: **0.76 g exploratory test MAE**.

The numbers looked almost too good, and the audit explained why. Many items came in repeated portion sizes, and COCO supplied accurate human masks. The count baseline was also explored **after** examining test results, so it isn't a fresh independent model-selection result.

I treat these as **human-mask benchmark results**, not a claim that the actual app can measure portions to within 1–2 grams.

## 3. Replacing COCO masks with SAM 3

The real application doesn't have human annotations, so I tested what happened when SAM 3 had to produce the masks.

In an initial **10-case pilot**, SAM 3 matched the COCO instance count in **4/10** examples. The mean absolute count error was **1.20 objects**, and an illustrative count-based mass calculation had **102.9 g MAE**.

Looking at the masks explained some of the failures: extra chicken-wing detections, tofu stacks split into individual blocks, and missed ribs and lamb shanks. Prompt wording mattered as well. On two development validation dishes, the prompt `ribs` averaged about **0.971 IoU**, whereas `meat ribs` worked worse. Lamb-shank detection was inconsistent.

For the small 20-case development validation using a COCO-trained model with SAM 3 features:

- **14/20 foods detected**, **6/20 missed**.
- **13.19 g MAE**, calculated **only for the 14 detected foods**.
- A simple reliability gate accepted 10/20 cases and achieved **7.41 g MAE on those accepted cases**, but still missed a chicken-wing error of **53.54 g**.

The detected-only MAE is not an error rate for all 20 foods.

## 4. Training directly with SAM 3 features

I also tried a smaller training experiment using SAM 3 masks on both sides, instead of human masks for training and SAM 3 for evaluation.

The experiment had **30 training dishes**, **12 validation dishes** and **23 validation dish–food targets**. SAM 3 detected **14/23** validation targets.

| Method | Validation MAE on the 14 detected targets |
|---|---:|
| Food-category median | **79.29 g** |
| Count and geometry | **105.08 g** |
| Geometry only | **110.72 g** |

The learned models did **not** beat the simple category-median baseline, so I didn't integrate them into the nutrition calculator.

## What the application actually uses

The live dashboard uses **Gemini food names**, **SAM 3 masks**, **USDA records**, and an **experimental portion heuristic** using mask area, an assumed plate diameter and rough food thickness/density values. When necessary, the user can choose an example serving size or enter a measured weight.

This heuristic is **not** the same as the Ridge or Extra Trees models above. Neither the heuristic nor the complete nutrition pipeline has been validated against a representative set of independently weighed real meals. The dashboard marks incomplete summaries when some identified foods are missing matches or weights, but can still miss oils, sauces or foods Gemini didn't recognize.

## What needs more testing

I'd like to evaluate the entire upload-to-nutrition workflow on meals whose ingredients are weighed separately, including food recognition errors, bad or missing masks, wrong USDA matches, estimated portion errors, and final calorie/macronutrient errors. That would give a much more useful result than comparing models on only the foods that happened to be detected.
