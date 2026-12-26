
import { useEffect, useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";

import {
  ScanLine,
  LayoutDashboard,
  UploadCloud,
  Image as ImageIcon,
  BrainCircuit,
  Activity,
  Database,
  CheckCircle2,
  X,
} from "lucide-react";

type WeightResponse = {
  status: "success" | "manual_weight_required";
  prediction_type: string;
  predicted_weight_g: number | null;
  model?: string;
  reason?: string;
  bright_fraction?: number;
  manual_entry_required?: boolean;
};

type UsdaMatch = {
  fdc_id: number;
  description: string;
  data_type: string;
  match_score?: number; // ranking heuristic, not model confidence
};

type AutoMatchEntry = {
  food_name: string;
  status: "auto_selected" | "review_required" | "error";
  selected_fdc_id: number | null;
  matches: UsdaMatch[];
  reason: string;
};

type NutritionDraft = {
  id: number;
  query: string;
  grams: string;
  matches: UsdaMatch[];
  fdcId: number | null;
  searching: boolean;
  searchError: string;
  autoStatus: "" | "auto_selected" | "review_required" | "user_selected";
  portionSource: "" | "manual" | "assumed_100g" | "photo_heuristic" | "reference_portion";
  matchReason?: string;
  photoMaskFraction?: number;
};

type Macros = {
  calories: number | null;
  protein_g: number | null;
  carbs_g: number | null;
  fat_g: number | null;
};

type NutritionResult = {
  status: "success" | "partial";
  source: string;
  total_grams: number;
  totals: Macros;
  note: string;
  items: {
    food_name: string;
    usda_description: string;
    data_type: string;
    fdc_id: number;
    grams: number;
    nutrients: Macros;
    per_100g: Macros;
  }[];
};

function newDraft(id: number, query = ""): NutritionDraft {
  return {
    id,
    query,
    grams: "",
    matches: [],
    fdcId: null,
    searching: false,
    searchError: "",
    autoStatus: "",
    portionSource: "",
  };
}

function showNutrient(value: number | null, unit: string): string {
  return value === null ? "Unavailable" : `${value.toFixed(1)} ${unit}`;
}

// Photo-based *heuristic*, not a trained/validated mass model.
// Visible mask area is scaled using an ASSUMED round plate, thickness and
// food-specific effective density. Image size alone cannot reveal grams.
type PortionProfile = { thicknessCm: number; effectiveDensity: number; description: string };

function portionProfile(foodName: string): PortionProfile | null {
  const name = foodName.toLowerCase().replace(/[_-]/g, " ");
  if (/\b(dill|parsley|cilantro|basil|mint|herbs?|chives?)\b/.test(name)) {
    return { thicknessCm: 0.25, effectiveDensity: 0.12, description: "loose herbs" };
  }
  if (/\b(onion|scallion|shallot)\b/.test(name)) {
    return { thicknessCm: 0.45, effectiveDensity: 0.75, description: "sliced onion" };
  }
  if (/\b(salad|lettuce|greens|spinach|arugula|rocket)\b/.test(name)) {
    return { thicknessCm: 1.6, effectiveDensity: 0.18, description: "loose leafy greens" };
  }
  if (/\b(tomato|tomatoes)\b/.test(name)) {
    return { thicknessCm: 1.8, effectiveDensity: 0.84, description: "fresh tomato" };
  }
  if (/\b(fr(en)?ch fries|fries|chips)\b/.test(name)) {
    return { thicknessCm: 1.2, effectiveDensity: 0.58, description: "fries" };
  }
  if (/\b(potato|potatoes|sweet potato)\b/.test(name)) {
    return { thicknessCm: 1.9, effectiveDensity: 0.83, description: "cooked potatoes" };
  }
  if (/\b(bread|toast|bun|sandwich|burger|hamburger)\b/.test(name)) {
    return { thicknessCm: 2.0, effectiveDensity: 0.34, description: "bread or sandwich" };
  }
  if (/\b(steak|beef|meatloaf|rib|pork|chicken|turkey|lamb|fish|salmon|tuna|shrimp|prawn|tofu|meatball)\b/.test(name)) {
    return { thicknessCm: 1.7, effectiveDensity: 0.96, description: "protein portion" };
  }
  if (/\b(rice|risotto|quinoa|couscous)\b/.test(name)) {
    return { thicknessCm: 1.8, effectiveDensity: 0.74, description: "cooked grains" };
  }
  if (/\b(pasta|noodle|spaghetti|lasagna)\b/.test(name)) {
    return { thicknessCm: 1.7, effectiveDensity: 0.68, description: "cooked pasta" };
  }
  if (/\b(egg|omelette|omelet)\b/.test(name)) {
    return { thicknessCm: 1.2, effectiveDensity: 0.95, description: "egg" };
  }
  if (/\b(carrot|cucumber|broccoli|cauliflower|pepper|zucchini|corn|vegetable|asparagus)\b/.test(name)) {
    return { thicknessCm: 1.1, effectiveDensity: 0.78, description: "vegetables" };
  }
  if (/\b(apple|pear|orange|banana|berries|strawberry|grape|fruit)\b/.test(name)) {
    return { thicknessCm: 2.5, effectiveDensity: 0.78, description: "fruit" };
  }
  // Unsupported categories must be user-entered, never silently assigned 100g.
  return null;
}

// Reference portions are *category-level example serving sizes*, NOT weights
// recovered from the image. Offered only when SAM 3 has no usable mask.
// Every fallback is prominently labeled and editable; no accuracy is claimed.
function referencePortionGrams(foodName: string): number | null {
  const name = normalizedFoodName(foodName);
  if (/\b(dill|parsley|basil|cilantro|chives|mint)\b/.test(name)) return 2;
  if (/\b(sesame|sunflower|chia)\b/.test(name) && /\b(seed|seeds)\b/.test(name)) return 5;
  if (/\b(onion|scallion|shallot)\b/.test(name)) return 10;
  if (/\b(salad|lettuce|greens|spinach|arugula)\b/.test(name)) return 35;
  if (/\b(tomato|tomatoes)\b/.test(name)) return 60;
  if (/\b(mozzarella|cheese)\b/.test(name)) return 30;
  if (/\b(egg|eggs|omelette|omelet)\b/.test(name)) return 60;
  if (/\b(bread|toast)\b/.test(name)) return 60;
  if (/\b(potato|potatoes|sweet potato)\b/.test(name)) return 120;
  if (/\b(rice|quinoa|couscous)\b/.test(name)) return 150;
  if (/\b(pasta|penne|noodle|spaghetti|lasagna)\b/.test(name)) return 160;
  if (/\b(broccoli|carrot|cucumber|cauliflower|zucchini|vegetable)\b/.test(name)) return 80;
  if (/\b(salmon|fish|steak|beef|chicken|pork|lamb|turkey|tofu|shrimp)\b/.test(name)) return 120;
  // Compound dishes and unknown ingredients require manual entry rather than
  // pretending that a generic serving size applies.
  return null;
}

function normalizedFoodName(food: string): string {
  return food.trim().toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

function photoPortionGrams(
  ratioOfImage: number,
  profile: PortionProfile,
  plateDiameterCm: number,
  plateShare: number,
): number | null {
  if (!Number.isFinite(ratioOfImage) || ratioOfImage <= 0 || ratioOfImage > 0.3) return null;
  if (!Number.isFinite(plateDiameterCm) || !Number.isFinite(plateShare) || plateShare <= 0) return null;
  const assumedPlateAreaCm2 = Math.PI * (plateDiameterCm / 2) ** 2;
  const visibleFoodAreaCm2 = (ratioOfImage / plateShare) * assumedPlateAreaCm2;
  const raw = visibleFoodAreaCm2 * profile.thicknessCm * profile.effectiveDensity;
  if (!Number.isFinite(raw) || raw <= 0 || raw > 2000) return null;
  // Round to avoid a false appearance of precision.
  return raw < 20 ? Math.max(1, Math.round(raw)) : Math.round(raw / 5) * 5;
}

// Identify omitted food rows by count, including duplicate food names.
// A partial nutrition total must never be mistaken for the whole meal.
function missingNutritionRows(foods: NutritionDraft[], result: NutritionResult): NutritionDraft[] {
  const included = new Map<string, number>();
  for (const row of result.items) {
    const key = normalizedFoodName(row.food_name);
    included.set(key, (included.get(key) ?? 0) + 1);
  }
  return foods.filter((food) => {
    const key = normalizedFoodName(food.query);
    const remaining = included.get(key) ?? 0;
    if (remaining > 0) {
      included.set(key, remaining - 1);
      return false;
    }
    return true;
  });
}

function portionSourcesWarning(foods: NutritionDraft[], excluded = 0): string {
  const usingPhoto = foods.some((food) => food.portionSource === "photo_heuristic");
  const usingAssumption = foods.some((food) => food.portionSource === "assumed_100g");
  const usingReference = foods.some((food) => food.portionSource === "reference_portion");
  const parts: string[] = [];
  if (usingPhoto) parts.push("PHOTO-BASED PORTIONS: Some weights use an unvalidated SAM 3/plate-size heuristic, not measured mass.");
  if (usingAssumption) parts.push("DEMONSTRATION: Some weights are fixed 100 g assumptions, not photo-based estimates.");
  if (usingReference) parts.push("REFERENCE PORTIONS: Some foods use generic serving-size examples because SAM 3 did not provide a usable mask. These are NOT inferred from the photo.");
  if (excluded > 0) parts.push(`PARTIAL MEAL: ${excluded} food(s) are excluded from these totals.`);
  if (!parts.length) parts.push("Nutritional values depend on entered weights and selected USDA records.");
  return `${parts.join(" ")} Check cooking methods and correct portion weights.`;
}

function App() {
  const [image, setImage] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [error, setError] = useState("");
  // Tracks whether Gemini is currently analyzing
  const [analyzing, setAnalyzing] = useState(false);

  // Stores the food recognition results
  const [analysisResult, setAnalysisResult] = useState<{
    status: string;
    filename: string;
    analysis_status: string;
    foods: string[];
    food_count: number;
    message: string;
  } | null>(null);

  // SAM 3 segmentation results (separate from Gemini recognition)
  const [segmenting, setSegmenting] = useState(false);
  const [segmentationError, setSegmentationError] = useState("");
  const [segmentationResult, setSegmentationResult] = useState<{
    status: string;
    overlay_data_url: string;
    width: number;
    height: number;
    regions: {
      food: string;
      detected: boolean;
      instances: number;
      mask_pixels: number;
      image_area_ratio: number;
      color_rgb: number[];
    }[];
  } | null>(null);

  // Total dish mass is separate from individual ingredient portion weights.
  const [weightLoading, setWeightLoading] = useState(false);
  const [weightError, setWeightError] = useState("");
  const [weightResult, setWeightResult] = useState<WeightResponse | null>(null);
  const [confirmedTotalWeight, setConfirmedTotalWeight] = useState("");

  // Nutrition uses individually entered edible-food weights and
  // confirmed USDA food IDs. Never infer these from total dish mass.
  const [nutritionFoods, setNutritionFoods] = useState<NutritionDraft[]>([]);
  const [nutritionLoading, setNutritionLoading] = useState(false);
  const [nutritionError, setNutritionError] = useState("");
  const [nutritionResult, setNutritionResult] = useState<NutritionResult | null>(null);
  // A demonstration preview uses explicit 100 g assumptions, NOT computer-vision mass estimates.
  const [quickPreviewNote, setQuickPreviewNote] = useState("");
  const [photoPortionNote, setPhotoPortionNote] = useState("");
  const [assumedPlateDiameter, setAssumedPlateDiameter] = useState("26");
  const [assumedPlateCoverage, setAssumedPlateCoverage] = useState("50");
  const [useReferenceFallback, setUseReferenceFallback] = useState(true);
  const [autoMatching, setAutoMatching] = useState(false);
  const [autoMatchError, setAutoMatchError] = useState("");
  // Invalidate previous USDA responses when a new image is selected/analyzed.
  const analysisGeneration = useRef(0);
  // Only auto-create the photo-based preview once per completed image analysis.
  const autoPortionPreviewStarted = useRef<number | null>(null);


  function clearNutritionState() {
    analysisGeneration.current += 1;
    setAutoMatching(false);
    setAutoMatchError("");
    setNutritionFoods([]);
    setNutritionError("");
    setNutritionResult(null);
    setQuickPreviewNote("");
    setPhotoPortionNote("");
  }

  function updateNutritionDraft(id: number, change: Partial<NutritionDraft>) {
    setNutritionFoods((old) => old.map((item) =>
      item.id === id ? { ...item, ...change } : item
    ));
    setNutritionResult(null);
    setNutritionError("");
    setQuickPreviewNote("");
    setPhotoPortionNote("");
  }

  function changeFoodName(id: number, query: string) {
    // Editing a label invalidates any previous USDA match.
    const current = nutritionFoods.find((food) => food.id === id);
    updateNutritionDraft(id, {
      query,
      matches: [],
      fdcId: null,
      searchError: "",
      searching: false,
      autoStatus: "",
      matchReason: "",
      ...(current?.portionSource === "photo_heuristic"
        ? { grams: "", portionSource: "" as const, photoMaskFraction: undefined }
        : {}),
    });
  }

  function addNutritionFood() {
    setNutritionFoods((old) => [
      ...old,
      newDraft(Math.max(0, ...old.map((item) => item.id)) + 1),
    ]);
    setNutritionResult(null);
    setNutritionError("");
  }

  function removeNutritionFood(id: number) {
    setNutritionFoods((old) => old.filter((item) => item.id !== id));
    setNutritionResult(null);
    setNutritionError("");
  }

  async function autoMatchUsda(foods: string[], generation: number) {
    setAutoMatching(true);
    setAutoMatchError("");
    try {
      const response = await fetch("/api/nutrition/auto-match", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ foods }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(typeof data.detail === "string" ? data.detail : `USDA matching failed (HTTP ${response.status}).`);
      }
      if (!Array.isArray(data.results)) {
        throw new Error("USDA matching returned an invalid response.");
      }
      if (generation !== analysisGeneration.current) return;
      const matched = data.results as AutoMatchEntry[];
      setNutritionFoods((old) => old.map((draft) => {
        const result = matched[draft.id - 1];
        if (!result || !draft.searching || draft.autoStatus === "user_selected" ||
            result.food_name.trim().toLowerCase() !== draft.query.trim().toLowerCase()) {
          return draft; // User changed this food while matching was in progress.
        }
        if (result.status === "error") {
          return { ...draft, searching: false, autoStatus: "" as const, searchError: result.reason };
        }
        const options = Array.isArray(result.matches) ? result.matches : [];
        return {
          ...draft,
          searching: false,
          matches: options,
          fdcId: result.status === "auto_selected" ? result.selected_fdc_id : null,
          autoStatus: result.status,
          matchReason: result.reason,
          searchError: options.length === 0 ? result.reason : "",
        };
      }));
      if (data.status === "partial") {
        setAutoMatchError("Some USDA searches were unsuccessful. Use the search buttons to retry them.");
      }
    } catch (err) {
      if (generation !== analysisGeneration.current) return;
      setAutoMatchError(err instanceof Error ? err.message : "Automatic USDA matching is unavailable.");
      setNutritionFoods((old) => old.map((draft) => ({ ...draft, searching: false })));
    } finally {
      if (generation === analysisGeneration.current) setAutoMatching(false);
    }
  }

  async function searchUsda(item: NutritionDraft) {
    const query = item.query.trim();
    if (query.length < 2 || item.searching) return;
    updateNutritionDraft(item.id, { searching: true, searchError: "", matches: [], fdcId: null, autoStatus: "" });
    try {
      const response = await fetch(`/api/nutrition/search?query=${encodeURIComponent(query)}`);
      const data = await response.json();
      if (!response.ok) {
        throw new Error(typeof data.detail === "string" ? data.detail : `USDA search failed (HTTP ${response.status}).`);
      }
      const matches = Array.isArray(data.matches) ? data.matches as UsdaMatch[] : [];
      setNutritionFoods((old) => old.map((current) =>
        current.id === item.id && current.query.trim() === query
          ? { ...current, matches, fdcId: null, autoStatus: "review_required", matchReason: "Manually searched USDA; review the ingredients and cooking method.", searchError: matches.length ? "" : "No USDA matches. Try a simpler food name.", searching: false }
          : current.id === item.id ? { ...current, searching: false } : current
      ));
    } catch (err) {
      setNutritionFoods((old) => old.map((current) =>
        current.id === item.id
          ? { ...current, searching: false, searchError: err instanceof Error ? err.message : "USDA search unavailable." }
          : current
      ));
    }
  }

  async function calculateNutritionFor(items: NutritionDraft[], previewNote = "") {
    if (nutritionLoading) return;
    if (!items.length || items.some((item) =>
      item.fdcId === null || !item.query.trim() || !Number.isFinite(Number(item.grams)) ||
      Number(item.grams) <= 0 || Number(item.grams) > 5000
    )) {
      setNutritionError("For each included food, select a USDA match and enter a valid portion weight (0–5000 g)." );
      return;
    }
    setNutritionLoading(true);
    setNutritionError("");
    setNutritionResult(null);
    setQuickPreviewNote("");
    const generation = analysisGeneration.current;
    try {
      const response = await fetch("/api/nutrition/calculate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          items: items.map((item) => ({
            food_name: item.query.trim(),
            fdc_id: item.fdcId,
            grams: Number(item.grams),
          })),
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(typeof data.detail === "string" ? data.detail : `Nutrition calculation failed (HTTP ${response.status}).`);
      }
      if (generation !== analysisGeneration.current) return;
      setNutritionResult(data as NutritionResult);
      setQuickPreviewNote(previewNote);
    } catch (err) {
      if (generation !== analysisGeneration.current) return;
      setNutritionError(err instanceof Error ? err.message : "Could not calculate nutrition.");
    } finally {
      if (generation === analysisGeneration.current) setNutritionLoading(false);
    }
  }

  function calculateNutrition() {
    if (!nutritionFoods.length || nutritionFoods.some((food) => food.fdcId === null)) {
      setNutritionError("Choose a USDA record for every food, then enter its edible portion weight to calculate the full meal.");
      return;
    }
    void calculateNutritionFor(nutritionFoods, portionSourcesWarning(nutritionFoods));
  }

  function calculateAvailableNutrition() {
    // Explicitly show PARTIAL totals instead of silently hiding missing foods.
    const eligible = nutritionFoods.filter((food) =>
      food.fdcId !== null && food.query.trim().length > 0 &&
      Number.isFinite(Number(food.grams)) && Number(food.grams) > 0 && Number(food.grams) <= 5000
    );
    if (!eligible.length) {
      setNutritionError("No foods have both a USDA match and a valid weight yet.");
      return;
    }
    const excluded = nutritionFoods.length - eligible.length;
    void calculateNutritionFor(eligible, portionSourcesWarning(eligible, excluded));
  }

  function previewNutritionWithAssumedPortions() {
    // This is a UI convenience to demonstrate nutrition lookups, NOT an ML weight prediction.
    const all = nutritionFoods.map((food) => ({
      ...food,
      grams: food.grams.trim() ? food.grams : "100",
      portionSource: food.grams.trim() ? food.portionSource : "assumed_100g" as const,
    }));
    setNutritionFoods(all);
    setPhotoPortionNote("");
    const eligible = all.filter((food) => food.fdcId !== null && food.query.trim());
    const excluded = all.length - eligible.length;
    if (!eligible.length) {
      setNutritionError("No USDA records are selected yet. Review at least one USDA match before using the demonstration preview.");
      return;
    }
    const note = `DEMONSTRATION ONLY: Blank portions were assumed to be 100 g each, not estimated from the photograph. ${excluded > 0 ? `${excluded} unmatched food(s) were excluded from these totals. ` : ""}Replace assumed portions with actual weights for more meaningful nutrition results.`;
    void calculateNutritionFor(eligible, note);
  }

  function estimatePhotoPortions() {
    if (!segmentationResult || !nutritionFoods.length || autoMatching || nutritionLoading) return;
    const diameter = Number(assumedPlateDiameter);
    const coveragePercent = Number(assumedPlateCoverage);
    if (!(diameter >= 18 && diameter <= 36) || !(coveragePercent >= 25 && coveragePercent <= 90)) {
      setNutritionError("Enter an assumed plate diameter of 18–36 cm and plate coverage of 25–90%.");
      return;
    }

    let suggested = 0;
    let referenceCount = 0;
    let skipped = 0;
    let manualKept = 0;
    const updated = nutritionFoods.map((food) => {
      // Never overwrite a value the user explicitly entered.
      if (food.portionSource === "manual" && Number(food.grams) > 0) {
        manualKept += 1;
        return food;
      }
      const region = segmentationResult.regions.find(
        (candidate) => normalizedFoodName(candidate.food) === normalizedFoodName(food.query)
      );
      const profile = portionProfile(food.query);
      // Very large instance counts sometimes reflect dozens of tiny erroneous
      // masks (e.g. corn kernels); don't present them as a sound photo estimate.
      const grams = (region?.detected && region.instances <= 12 && profile)
        ? photoPortionGrams(region.image_area_ratio, profile, diameter, coveragePercent / 100)
        : null;
      if (grams !== null) {
        suggested += 1;
        return {
          ...food,
          grams: String(grams),
          portionSource: "photo_heuristic" as const,
          photoMaskFraction: region!.image_area_ratio,
        };
      }
      // This fills in common foods without SAM 3 detections with a visibly
      // labelled category-level example serving, NOT a photo measurement.
      const reference = useReferenceFallback ? referencePortionGrams(food.query) : null;
      if (reference !== null) {
        referenceCount += 1;
        return {
          ...food,
          grams: String(reference),
          portionSource: "reference_portion" as const,
          photoMaskFraction: undefined,
        };
      }
      skipped += 1;
      return { ...food, grams: "", portionSource: "" as const, photoMaskFraction: undefined };
    });
    setNutritionFoods(updated);
    setNutritionResult(null);
    setNutritionError("");
    setQuickPreviewNote("");
    const summary = `${suggested} photo-mask suggestion(s); ${referenceCount} generic reference portion(s) (NOT image estimates); ${skipped} still need weights; ${manualKept} manual entries preserved.`;
    setPhotoPortionNote(summary);

    const eligible = updated.filter((food) => food.fdcId !== null && Number(food.grams) > 0);
    const excluded = updated.length - eligible.length;
    if (!eligible.length) {
      setNutritionError("No estimated/entered food has a selected USDA record yet. Review the matches, then calculate nutrition.");
      return;
    }
    const note = `EXPERIMENTAL PORTION PREVIEW — NOT A TRAINED WEIGHT PREDICTION. ${suggested} weights use SAM 3 masks plus ASSUMED ${diameter} cm plate / ${coveragePercent}% image coverage and rough thickness/density; ${referenceCount} use generic reference servings NOT inferred from the photo. All portions are unvalidated approximations. ${excluded > 0 ? `${excluded} item(s) lack a weight or confirmed USDA match and are EXCLUDED. ` : ""}Review or measure portions before relying on totals.`;
    void calculateNutritionFor(eligible, note);
  }

  // One-click flow: after Gemini, USDA matching, and SAM 3 are finished,
  // automatically create a *partial* preview using the image heuristic.
  // This runs once per image analysis, not on every user correction.
  useEffect(() => {
    if (!analysisResult || !segmentationResult || analyzing || segmenting || autoMatching || nutritionLoading) return;
    if (nutritionFoods.length === 0 || nutritionFoods.some((food) => food.searching)) return;
    const generation = analysisGeneration.current;
    if (autoPortionPreviewStarted.current === generation) return;
    autoPortionPreviewStarted.current = generation;
    estimatePhotoPortions();
    // Intentionally keyed to analysis readiness, not the body of the estimation function.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [analysisResult, segmentationResult, analyzing, segmenting, autoMatching, nutritionLoading, nutritionFoods]);

  function clearWeightState() {
    setWeightResult(null);
    setWeightError("");
    setConfirmedTotalWeight("");
  }

  useEffect(() => {
    if (!image) {
      setPreview(null);
      return;
    }

    const url = URL.createObjectURL(image);
    setPreview(url);

    return () => URL.revokeObjectURL(url);
  }, [image]);

  function selectImage(file?: File) {
    if (!file) return;

    if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
      setError("Please select a JPG, PNG or WebP image.");
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setError("The image must be smaller than 10 MB.");
      return;
    }
    setError("");
    setAnalysisResult(null);
    setSegmentationResult(null);
    setSegmentationError("");
    clearWeightState();
    clearNutritionState();
    setImage(file);
  }

  function handleChange(event: ChangeEvent<HTMLInputElement>) {
    selectImage(event.target.files?.[0]);
    event.target.value = "";
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    selectImage(event.dataTransfer.files[0]);
  }
  // ==========================================
  // SEND IMAGE TO FASTAPI FOR GEMINI ANALYSIS
  // ==========================================

  async function analyzeImage() {
    if (!image || analyzing) return;

    setAnalyzing(true);
    setError("");
    setAnalysisResult(null);
    setSegmentationResult(null);
    setSegmentationError("");
    clearWeightState();
    clearNutritionState();

    // Prepare the uploaded image
    const formData = new FormData();

    formData.append("file", image);

    try {
      // Send the photograph to our Python backend
      const response = await fetch("/api/analyze", {
        method: "POST",
        body: formData,
      });

      // A busy upstream service can return an error page instead of JSON.
      // Preserve the selected image and display an actionable retry message.
      const data = await response.json().catch(() => null);

      if (!response.ok) {
        if (response.status === 429) {
          throw new Error(
            "Gemini has temporarily reached its request limit. Your photo is still selected; try Analyze Food again later."
          );
        }
        if ([502, 503, 504].includes(response.status)) {
          throw new Error(
            "The AI image-analysis service is temporarily busy or unavailable. Your photo is still selected; try Analyze Food again."
          );
        }
        throw new Error(
          typeof data?.detail === "string"
            ? data.detail
            : `Food recognition failed (HTTP ${response.status}).`
        );
      }

      if (!data || !Array.isArray(data.foods)) {
        throw new Error(
          "The image-analysis service returned an unexpected response. Please try Analyze Food again."
        );
      }

      // Show Gemini results even if SAM 3 subsequently fails.
      setAnalysisResult(data);
      const recognizedFoods: string[] = Array.isArray(data.foods)
        ? (data.foods as unknown[]).filter((food): food is string => typeof food === "string").slice(0, 15)
        : [];
      setNutritionFoods(recognizedFoods.map((food, index) => ({
        ...newDraft(index + 1, food), searching: true,
      })));
      if (recognizedFoods.length > 0) {
        // Start USDA matching while SAM 3 processes the same image.
        // No item-level weights are invented by this step.
        void autoMatchUsda(recognizedFoods, analysisGeneration.current);
      }

      if (Array.isArray(data.foods) && data.foods.length > 0) {
        const segmentationForm = new FormData();
        segmentationForm.append("file", image);
        segmentationForm.append("foods", JSON.stringify(data.foods));

        setSegmenting(true);
        try {
          const segmentationResponse = await fetch("/api/segment", {
            method: "POST",
            body: segmentationForm,
          });
          const segmentationData = await segmentationResponse.json().catch(() => null);
          if (!segmentationResponse.ok) {
            throw new Error(
              [502, 503, 504].includes(segmentationResponse.status)
                ? "SAM 3 segmentation is temporarily unavailable. Food recognition results are still shown."
                : typeof segmentationData?.detail === "string"
                  ? segmentationData.detail
                  : `Segmentation failed (HTTP ${segmentationResponse.status}).`
            );
          }
          if (!segmentationData || !Array.isArray(segmentationData.regions)) {
            throw new Error("SAM 3 returned an unexpected response; food recognition is still available.");
          }
          setSegmentationResult(segmentationData);
        } catch (segmentationErr) {
          setSegmentationError(
            segmentationErr instanceof Error
              ? segmentationErr.message
              : "SAM 3 segmentation unavailable."
          );
        } finally {
          setSegmenting(false);
        }
      }

    } catch (err) {
      setError(
        err instanceof TypeError
          ? "Cannot reach the FastAPI server. Check that Terminal 2 is running on port 8000, then try Analyze Food again."
          : err instanceof Error
            ? err.message
            : "Unable to connect to FastAPI."
      );

    } finally {
      setAnalyzing(false);
    }
  }

  async function estimateWeight() {
    if (!image || weightLoading || analyzing || segmenting) return;
    setWeightLoading(true);
    setWeightError("");
    setWeightResult(null);

    try {
      const form = new FormData();
      form.append("file", image);
      const response = await fetch("/api/weight", { method: "POST", body: form });
      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : `Weight estimation failed (HTTP ${response.status}).`
        );
      }
      if (data.status !== "success" && data.status !== "manual_weight_required") {
        throw new Error("The weight service returned an unexpected result.");
      }
      setWeightResult(data as WeightResponse);

      if (data.status === "success" && typeof data.predicted_weight_g === "number") {
        setConfirmedTotalWeight(String(data.predicted_weight_g));
      }
    } catch (err) {
      setWeightError(err instanceof Error ? err.message : "Weight estimation unavailable.");
    } finally {
      setWeightLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 lg:flex">

      {/* Sidebar */}
      <aside className="bg-[#111C32] p-7 text-white lg:min-h-screen lg:w-64">
        <div className="flex items-center gap-3">
          <div className="rounded-xl bg-blue-600 p-3">
            <ScanLine size={24} />
          </div>
          <div>
            <h1 className="text-xl font-bold">PlateVision</h1>
            <p className="text-xs text-slate-400">AI Nutrition Platform</p>
          </div>
        </div>

        <p className="mt-12 text-xs uppercase tracking-widest text-slate-500">
          Workspace
        </p>

        <div className="mt-4 flex items-center gap-3 rounded-xl bg-blue-600/20 p-3 text-blue-300">
          <LayoutDashboard size={18} />
          <span className="text-sm font-medium">Dashboard</span>
        </div>

        <p className="mt-10 text-xs uppercase tracking-widest text-slate-500">
          Processing Pipeline
        </p>

        <div className="mt-5 space-y-6 text-sm text-slate-300">
          <div className="flex items-center gap-3">
            <BrainCircuit size={18} /> Gemini Recognition
          </div>
          <div className="flex items-center gap-3">
            <ScanLine size={18} /> SAM 3 Segmentation
          </div>
          <div className="flex items-center gap-3">
            <Activity size={18} /> Weight Prediction
          </div>
          <div className="flex items-center gap-3">
            <Database size={18} /> USDA Nutrition
          </div>
        </div>
      </aside>

      {/* Main Dashboard */}
      <main className="min-w-0 flex-1 p-6 md:p-10">

        <header className="mb-8">
          <p className="text-sm text-slate-500">Workspace / Dashboard</p>
          <h2 className="mt-2 text-3xl font-bold">Food Analysis</h2>
          <p className="mt-2 text-slate-500">
            Intelligent food recognition and nutritional estimation.
          </p>
        </header>

        {/* Hero */}
        <section className="rounded-3xl bg-gradient-to-r from-[#172D58] to-[#3669C8] p-8 text-white">
          <div className="flex items-center gap-2 text-sm text-blue-200">
            <CheckCircle2 size={16} />
            Computer Vision Research Project
          </div>
          <h2 className="mt-5 text-3xl font-bold">
            Understand what's on your plate.
          </h2>
          <p className="mt-3 max-w-xl text-sm leading-6 text-blue-100">
            Powered by Gemini, SAM 3, machine learning and
            USDA FoodData Central.
          </p>
        </section>

        {/* Research Metrics */}
        <div className="mt-7 grid gap-4 md:grid-cols-3">
          {[
            ["Test MAE", "156.90 g", "Experimental dish-weight estimator"],
            ["Test Dishes", "34", "Held-out evaluation"],
            ["Error Improvement", "5.51%", "Compared with RGB-only model"],
          ].map(([label, value, description]) => (
            <div
              key={label}
              className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm"
            >
              <p className="text-sm text-slate-500">{label}</p>
              <p className="mt-3 text-3xl font-bold">{value}</p>
              <p className="mt-2 text-xs text-slate-400">{description}</p>
            </div>
          ))}
        </div>

        {/* Image Upload */}
        <section className="mt-7 rounded-3xl border border-slate-200 bg-white p-7 shadow-sm">
          <div className="mb-6 flex items-center gap-3">
            <ImageIcon className="text-blue-600" />
            <div>
              <h3 className="text-xl font-bold">Analyze Your Meal</h3>
              <p className="text-sm text-slate-500">
                Upload a photograph to begin.
              </p>
            </div>
          </div>

          <div
            onDragOver={(event) => event.preventDefault()}
            onDrop={handleDrop}
            className="rounded-2xl border-2 border-dashed border-slate-300 bg-slate-50 p-8 text-center"
          >
            {preview ? (
              <div className="relative mx-auto max-w-lg">
                <img
                  src={preview}
                  alt="Uploaded food preview"
                  className="mx-auto max-h-80 rounded-xl object-contain"
                />
                <button
                  type="button"
                  aria-label="Remove image"
                  onClick={() => {
                    setImage(null);
                    setAnalysisResult(null);
                    setSegmentationResult(null);
                    setSegmentationError("");
                    clearWeightState();
                    clearNutritionState();
                  }}
                  className="absolute right-2 top-2 rounded-full bg-slate-900 p-2 text-white"
                >
                  <X size={16} />
                </button>
              </div>
            ) : (
              <>
                <UploadCloud
                  className="mx-auto text-blue-500"
                  size={42}
                />
                <p className="mt-4 font-semibold">
                  Drag and drop a food image
                </p>
                <p className="mt-2 text-sm text-slate-500">
                  JPG, PNG or WebP, up to 10 MB
                </p>
              </>
            )}

            <label className="mt-6 inline-block cursor-pointer rounded-xl bg-blue-600 px-6 py-3 text-sm font-semibold text-white hover:bg-blue-700">
              {image ? "Choose another image" : "Browse Files"}
              <input
                type="file"
                accept="image/jpeg,image/png,image/webp"
                onChange={handleChange}
                className="hidden"
              />
            </label>
          </div>

          {error && (
            <p role="alert" className="mt-4 text-sm text-red-600">
              {error}
            </p>
          )}

          {image && (
            <p className="mt-4 text-sm text-slate-600">
              Selected: <strong>{image.name}</strong>
            </p>
          )}
{/* ==========================================
    ANALYZE FOOD BUTTON
========================================== */}

<button
  type="button"
  onClick={analyzeImage}
  disabled={!image || analyzing}
  className="mt-6 w-full rounded-xl bg-blue-600 px-6 py-4 font-semibold text-white transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-slate-300"
>
  {segmenting ? "Segmenting Food..." : analyzing ? "Analyzing Food..." : "Analyze Food"}
</button>


{/* ==========================================
    GEMINI FOOD RECOGNITION RESULTS
========================================== */}

{analysisResult && (

  <div className="mt-6 rounded-2xl border border-emerald-200 bg-emerald-50 p-6">

    {/* Result Header */}

    <div className="flex items-center gap-3">

      <CheckCircle2
        size={24}
        className="text-emerald-600"
      />

      <div>

        <h3 className="text-lg font-bold text-emerald-900">
          Food Recognition Complete
        </h3>

        <p className="mt-1 text-sm text-emerald-700">
          Gemini successfully analyzed your photograph.
        </p>

      </div>

    </div>


    {/* Food Items */}

    <div className="mt-6">

      <h4 className="mb-4 font-semibold text-slate-800">
        Detected Food Items
      </h4>

      {analysisResult.foods.length === 0 ? (

        <p className="text-sm text-slate-600">
          No recognizable food items were detected.
        </p>

      ) : (

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">

          {analysisResult.foods.map((food, index) => (

            <div
              key={`${food}-${index}`}
              className="flex items-center gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm"
            >

              {/* Food Icon */}

              <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-blue-50 text-blue-600">

                <ScanLine size={20} />

              </div>


              {/* Food Name */}

              <div>

                <p className="text-xs text-slate-400">
                  Food {index + 1}
                </p>

                <p className="text-sm font-semibold text-slate-800">
                  {food}
                </p>

              </div>

            </div>

          ))}

        </div>

      )}

    </div>


    {/* Recognition Summary */}

    <div className="mt-6 border-t border-emerald-200 pt-4">

      <p className="text-sm text-slate-600">
        Total detected food items:

        <span className="ml-2 font-bold text-slate-900">
          {analysisResult.food_count}
        </span>

      </p>

      <p className="mt-2 text-xs text-slate-500">
        Food labels are AI-generated. You can edit them and confirm USDA matches
        in the nutrition calculator below.
      </p>

    </div>

  </div>

)}
          {/* SAM 3 output: the server returns an actual colored segmentation overlay. */}
          {segmentationError && (
            <p role="alert" className="mt-4 rounded-xl bg-amber-50 p-4 text-sm text-amber-800">
              Food recognition succeeded, but SAM 3 could not finish: {segmentationError}
            </p>
          )}
          {segmentationResult && (
            <div className="mt-6 rounded-2xl border border-slate-200 bg-white p-6">
              <h3 className="text-lg font-bold">SAM 3 Segmentation</h3>
              <p className="mt-1 text-sm text-slate-500">
                Segmented food regions are estimates, not measured weights.
              </p>
              <img
                src={segmentationResult.overlay_data_url}
                alt="Food segmentation overlay generated by SAM 3"
                className="mt-5 max-h-[520px] w-full rounded-xl bg-slate-100 object-contain"
              />
              <div className="mt-5 grid gap-3 sm:grid-cols-2">
                {segmentationResult.regions.map((region, i) => (
                  <div key={`${region.food}-${i}`} className="flex items-center gap-3 rounded-xl border border-slate-200 p-3">
                    <span
                      aria-hidden="true"
                      className="h-4 w-4 shrink-0 rounded-full"
                      style={{ backgroundColor: `rgb(${region.color_rgb.join(",")})` }}
                    />
                    <div>
                      <p className="text-sm font-medium">{region.food}</p>
                      <p className="text-xs text-slate-500">
                        {region.detected
                          ? `${(region.image_area_ratio * 100).toFixed(1)}% of image pixels`
                          : "No usable mask detected"}
                      </p>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Weight model is deliberately requested separately: SAM 3 inference is expensive. */}
          {analysisResult && (
            <section className="mt-6 rounded-2xl border border-slate-200 bg-slate-50 p-6">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <h3 className="text-lg font-bold text-slate-900">
                    Experimental total dish weight
                  </h3>
                  <p className="mt-1 max-w-xl text-sm leading-6 text-slate-600">
                    Our Ridge model estimates the mass of the entire dish, not each food item.
                    Some photos are outside the model's training range.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={estimateWeight}
                  disabled={!image || weightLoading || analyzing || segmenting}
                  className="rounded-xl bg-blue-600 px-5 py-3 text-sm font-semibold text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-slate-300"
                >
                  {weightLoading ? "Estimating..." : "Try automatic weight estimate"}
                </button>
              </div>

              {weightError && (
                <p role="alert" className="mt-4 rounded-xl bg-red-50 p-4 text-sm text-red-700">
                  Could not estimate weight: {weightError}. You can enter a measured weight below.
                </p>
              )}

              {weightResult?.status === "manual_weight_required" && (
                <div className="mt-4 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
                  <strong>Manual weight required.</strong> {weightResult.reason || "This photo is outside the supported range."}
                  <p className="mt-2 text-xs">No automatic weight was assigned.</p>
                </div>
              )}

              {weightResult?.status === "success" && weightResult.predicted_weight_g !== null && (
                <div className="mt-4 rounded-xl border border-blue-200 bg-blue-50 p-4">
                  <p className="text-xs font-semibold uppercase tracking-wide text-blue-700">Model estimate · total dish</p>
                  <p className="mt-1 text-3xl font-bold text-blue-950">
                    {weightResult.predicted_weight_g.toFixed(1)} g
                  </p>
                  <p className="mt-1 text-xs text-blue-800">
                    Experimental only. Held-out NutritionVerse MAE: 156.90 g on 34 dishes.
                    Accuracy on your photographs is unknown.
                  </p>
                </div>
              )}

              <label htmlFor="confirmed-weight" className="mt-5 block text-sm font-semibold text-slate-800">
                Measured or corrected total dish weight (g)
              </label>
              <input
                id="confirmed-weight"
                type="number"
                min="1"
                max="10000"
                step="1"
                inputMode="decimal"
                value={confirmedTotalWeight}
                onChange={(event) => setConfirmedTotalWeight(event.target.value)}
                placeholder="Enter a known weight in grams"
                className="mt-2 w-full max-w-sm rounded-xl border border-slate-300 bg-white px-4 py-3 text-sm outline-none focus:border-blue-500"
              />
              <p className="mt-3 text-xs leading-5 text-slate-500">
                This input is for the whole dish. USDA nutrition uses separate food-item
                weights; we do not divide dish mass using pixel area alone.
              </p>
            </section>
          )}

          {/* USDA nutrition: editable food names, confirmed USDA IDs and grams. */}
          {analysisResult && (
            <section className="mt-6 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <div className="flex items-center gap-2">
                    <Database size={22} className="text-blue-600" />
                    <h3 className="text-xl font-bold text-slate-900">USDA Nutrition Calculator</h3>
                  </div>
                  <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-600">
                    USDA records are automatically suggested from Gemini's food labels; unclear records require review.
                    Portion previews combine unvalidated SAM 3-based suggestions and, when enabled, clearly labeled
                    reference serving sizes for foods without usable masks. They are not measured masses.
                    Verify every cooking method, ingredient, and portion.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={addNutritionFood}
                  className="rounded-xl border border-blue-200 bg-blue-50 px-4 py-2 text-sm font-semibold text-blue-700 hover:bg-blue-100"
                >
                  + Add food
                </button>
              </div>

              {autoMatching && (
                <p role="status" className="mt-4 rounded-xl bg-blue-50 p-3 text-sm text-blue-800">
                  Automatically searching USDA for detected foods…
                </p>
              )}
              {autoMatchError && (
                <p role="alert" className="mt-4 rounded-xl bg-amber-50 p-3 text-sm text-amber-800">
                  {autoMatchError} You can still search manually.
                </p>
              )}
              {nutritionFoods.length === 0 && (
                <p className="mt-5 rounded-xl bg-amber-50 p-4 text-sm text-amber-800">
                  No foods were detected. Click "+ Add food" to enter one manually.
                </p>
              )}

              {nutritionFoods.length > 0 && (
                <div className="mt-4 rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-sm text-slate-700">
                  <strong>Meal coverage:</strong> {nutritionFoods.filter((food) => food.fdcId !== null).length}/{nutritionFoods.length} foods have a USDA record;
                  {" "}{nutritionFoods.filter((food) => Number(food.grams) > 0).length}/{nutritionFoods.length} have an entered or suggested weight.
                  {nutritionFoods.some((food) => food.fdcId === null) && (
                    <span className="ml-1 font-semibold text-amber-800">Unmatched foods will not contribute to calorie totals.</span>
                  )}
                </div>
              )}

              <div className="mt-5 rounded-2xl border border-blue-200 bg-blue-50 p-5">
                <h4 className="text-base font-bold text-blue-950">Experimental photo-based portion suggestions</h4>
                <p className="mt-2 text-sm leading-6 text-blue-900">
                  Uses each food's <strong>SAM 3 segmented area</strong> plus an assumed plate size and
                  rough food-specific thickness/density to suggest individual grams. These weights
                  vary with the photo, but <strong>are not predicted by our trained ML weight model</strong>.
                  Camera angle, hidden food volume, inaccurate masks and plate scale can cause large errors.
                </p>
                <label className="mt-4 flex items-center gap-2 text-sm font-medium text-blue-950">
                  <input
                    type="checkbox"
                    checked={useReferenceFallback}
                    onChange={(event) => {
                      setUseReferenceFallback(event.target.checked);
                      setNutritionResult(null);
                      setPhotoPortionNote("Fallback setting changed; rerun photo portion estimation.");
                    }}
                    className="h-4 w-4 accent-blue-600"
                  />
                  Use clearly labeled example serving sizes where SAM 3 cannot estimate a portion (not derived from the photograph)
                </label>
                <div className="mt-4 flex flex-wrap gap-4">
                  <label className="text-sm font-medium text-blue-950">
                    Assumed plate diameter (cm)
                    <input
                      type="number"
                      min="18"
                      max="36"
                      step="1"
                      value={assumedPlateDiameter}
                      onChange={(event) => {
                        setAssumedPlateDiameter(event.target.value);
                        setNutritionResult(null);
                        setQuickPreviewNote("");
                        setPhotoPortionNote("Plate assumption changed; click the photo estimation button again.");
                      }}
                      className="mt-2 block w-44 rounded-xl border border-blue-200 bg-white p-3 text-slate-900"
                    />
                  </label>
                  <label className="text-sm font-medium text-blue-950">
                    Assumed plate area in image (%)
                    <input
                      type="number"
                      min="25"
                      max="90"
                      step="5"
                      value={assumedPlateCoverage}
                      onChange={(event) => {
                        setAssumedPlateCoverage(event.target.value);
                        setNutritionResult(null);
                        setQuickPreviewNote("");
                        setPhotoPortionNote("Plate assumption changed; click the photo estimation button again.");
                      }}
                      className="mt-2 block w-44 rounded-xl border border-blue-200 bg-white p-3 text-slate-900"
                    />
                  </label>
                </div>
                <p className="mt-2 text-xs text-blue-800">
                  Default assumptions are 26 cm and 50%. These are NOT measured from your photograph.
                  A preliminary nutrition preview runs automatically after analysis; use this button to recalculate after changing assumptions.
                  Review every suggested weight.
                </p>
                <button
                  type="button"
                  onClick={estimatePhotoPortions}
                  disabled={!segmentationResult || segmenting || analyzing || autoMatching || nutritionLoading || nutritionFoods.length === 0}
                  className="mt-4 rounded-xl bg-blue-700 px-5 py-3 text-sm font-semibold text-white hover:bg-blue-800 disabled:cursor-not-allowed disabled:bg-slate-300"
                >
                  {autoMatching ? "Waiting for USDA matching..." : "Estimate photo portions & calculate nutrition"}
                </button>
                {!segmentationResult && (
                  <p className="mt-2 text-xs text-amber-900">Run food analysis and wait for SAM 3 segmentation first.</p>
                )}
                {photoPortionNote && (
                  <p role="status" className="mt-3 rounded-lg bg-white px-3 py-2 text-sm text-blue-900">{photoPortionNote}</p>
                )}
              </div>

              <div className="mt-5 space-y-4">
                {nutritionFoods.map((food, index) => (
                  <div key={food.id} className="rounded-2xl border border-slate-200 bg-slate-50 p-4 sm:p-5">
                    <div className="flex items-center justify-between gap-2">
                      <h4 className="font-semibold text-slate-800">Food {index + 1}</h4>
                      <button
                        type="button"
                        onClick={() => removeNutritionFood(food.id)}
                        className="text-xs font-semibold text-red-600 hover:underline"
                      >
                        Remove
                      </button>
                    </div>

                    <div className="mt-3 grid gap-4 lg:grid-cols-[1fr_auto]">
                      <label className="block text-sm font-medium text-slate-700">
                        Food name (editable)
                        <input
                          aria-label={`Food ${index + 1} name`}
                          type="text"
                          maxLength={120}
                          value={food.query}
                          onChange={(event) => changeFoodName(food.id, event.target.value)}
                          placeholder="e.g. grilled chicken breast"
                          className="mt-2 w-full rounded-xl border border-slate-300 bg-white px-3 py-3 text-sm outline-none focus:border-blue-500"
                        />
                      </label>
                      <button
                        type="button"
                        onClick={() => searchUsda(food)}
                        disabled={food.searching || food.query.trim().length < 2}
                        className="self-end rounded-xl bg-blue-600 px-4 py-3 text-sm font-semibold text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-slate-300"
                      >
                        {food.searching ? "Searching USDA..." : food.matches.length ? "Search again" : "Find USDA matches"}
                      </button>
                    </div>

                    {food.searchError && (
                      <p role="alert" className="mt-3 text-sm text-amber-800">{food.searchError}</p>
                    )}

                    {food.autoStatus === "auto_selected" && food.fdcId !== null && (
                      <p className="mt-3 text-xs font-semibold text-emerald-700">
                        USDA match suggested automatically. Please verify it before calculating.
                      </p>
                    )}
                    {food.autoStatus === "review_required" && food.matches.length > 0 && (
                      <p className="mt-3 text-xs font-semibold text-amber-800">
                        Review needed: {food.matchReason || "Several plausible USDA records; select the correct ingredient and preparation."}
                      </p>
                    )}
                    {food.matches.length > 0 && (
                      <label className="mt-4 block text-sm font-medium text-slate-700">
                        Choose the best USDA match (check cooking method and ingredients)
                        <select
                          aria-label={`USDA match for food ${index + 1}`}
                          value={food.fdcId ?? ""}
                          onChange={(event) => updateNutritionDraft(food.id, {
                            fdcId: event.target.value ? Number(event.target.value) : null,
                            autoStatus: event.target.value ? "user_selected" : "review_required",
                          })}
                          className="mt-2 w-full rounded-xl border border-slate-300 bg-white px-3 py-3 text-sm outline-none focus:border-blue-500"
                        >
                          <option value="">Select a USDA food…</option>
                          {food.matches.map((match) => (
                            <option key={match.fdc_id} value={match.fdc_id}>
                              {match.description} ({match.data_type}; FDC {match.fdc_id})
                            </option>
                          ))}
                        </select>
                      </label>
                    )}

                    <label className="mt-4 block text-sm font-medium text-slate-700">
                      Edible portion weight (grams)
                      <input
                        aria-label={`Weight in grams for food ${index + 1}`}
                        type="number"
                        min="0.1"
                        max="5000"
                        step="0.1"
                        inputMode="decimal"
                        value={food.grams}
                        onChange={(event) => updateNutritionDraft(food.id, {
                          grams: event.target.value,
                          portionSource: event.target.value ? "manual" : "",
                          photoMaskFraction: undefined,
                        })}
                        placeholder="e.g. 120"
                        className="mt-2 w-full max-w-xs rounded-xl border border-slate-300 bg-white px-3 py-3 text-sm outline-none focus:border-blue-500"
                      />
                    </label>
                    {food.portionSource === "photo_heuristic" && (
                      <p className="mt-2 text-xs font-semibold text-amber-800">
                        Experimental photo-based suggestion — SAM 3 mask occupies {((food.photoMaskFraction ?? 0) * 100).toFixed(1)}% of image.
                        Assumed plate scale and food thickness; please correct if possible.
                      </p>
                    )}
                    {food.portionSource === "reference_portion" && (
                      <p className="mt-2 text-xs font-semibold text-amber-800">
                        Generic reference serving — NOT inferred from your photograph; replace with a measured weight if possible.
                      </p>
                    )}
                    {food.portionSource === "assumed_100g" && (
                      <p className="mt-2 text-xs font-medium text-amber-800">Demonstration-only 100 g assumption — not based on the photo.</p>
                    )}
                    {food.portionSource === "manual" && (
                      <p className="mt-2 text-xs font-medium text-slate-600">User-entered weight.</p>
                    )}
                    {food.fdcId !== null && (
                      <p className="mt-3 text-xs font-medium text-emerald-700">
                        {food.autoStatus === "auto_selected" ? "Suggested" : "Selected"} USDA record.
                        Verify the food and portion weight before calculating.
                      </p>
                    )}
                  </div>
                ))}
              </div>

              {confirmedTotalWeight && Number(confirmedTotalWeight) > 0 && (
                <p className="mt-4 rounded-xl bg-blue-50 p-3 text-xs leading-5 text-blue-900">
                  Total dish weight field: {confirmedTotalWeight} g. This is a separate
                  measurement/experimental estimate, not a substitute for individual edible-food weights.
                  {nutritionFoods.some((food) => Number(food.grams) > 0) && (
                    <> Current entered food portions sum to {nutritionFoods.reduce((sum, food) => sum + (Number(food.grams) || 0), 0).toFixed(1)} g.</>
                  )}
                </p>
              )}

              {nutritionError && (
                <p role="alert" className="mt-4 rounded-xl bg-red-50 p-4 text-sm text-red-700">{nutritionError}</p>
              )}

              <div className="mt-5 rounded-xl border border-amber-200 bg-amber-50 p-4">
                <p className="text-sm font-semibold text-amber-950">Want to see a nutrition preview without weighing every ingredient?</p>
                <p className="mt-1 text-xs leading-5 text-amber-900">
                  This demonstration can fill blank portions with an assumed 100 g per food and calculate nutrition for available USDA matches.
                  These are <strong>not weights measured or predicted from the image</strong>. Unmatched foods are excluded from the preview totals.
                </p>
                <button
                  type="button"
                  onClick={previewNutritionWithAssumedPortions}
                  disabled={nutritionLoading || autoMatching || nutritionFoods.length === 0 || nutritionFoods.some((food) => food.searching)}
                  className="mt-3 rounded-xl border border-amber-400 bg-white px-4 py-2 text-sm font-semibold text-amber-950 hover:bg-amber-100 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  Preview using 100 g assumptions
                </button>
              </div>

              <button
                type="button"
                onClick={calculateNutrition}
                disabled={nutritionLoading || nutritionFoods.length === 0 || nutritionFoods.some((food) => food.searching)}
                className="mt-5 w-full rounded-xl bg-emerald-600 px-5 py-3 font-semibold text-white transition hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-slate-300"
              >
                {nutritionLoading ? "Calculating USDA nutrition..." : "Calculate calories & macros"}
              </button>

              <button
                type="button"
                onClick={calculateAvailableNutrition}
                disabled={nutritionLoading || autoMatching || nutritionFoods.length === 0 || nutritionFoods.some((food) => food.searching)}
                className="mt-3 w-full rounded-xl border border-amber-300 bg-amber-50 px-5 py-3 font-semibold text-amber-900 hover:bg-amber-100 disabled:cursor-not-allowed disabled:opacity-50"
              >
                Calculate available foods (label incomplete totals)
              </button>

              {nutritionResult && (
                <div className="mt-6 border-t border-slate-200 pt-6">
                  <h4 className="text-lg font-bold text-slate-900">
                    {missingNutritionRows(nutritionFoods, nutritionResult).length > 0
                      ? "Partial nutrition summary — not the whole meal"
                      : "Nutrition summary — all listed foods included"}
                  </h4>
                  {missingNutritionRows(nutritionFoods, nutritionResult).length > 0 && (
                    <div role="alert" className="mt-3 rounded-xl border border-amber-300 bg-amber-50 p-4 text-sm text-amber-950">
                      <p className="font-bold">
                        Only {nutritionResult.items.length} of {nutritionFoods.length} listed foods contribute to these totals.
                        The calories shown are NOT an estimate for the entire plate.
                      </p>
                      <p className="mt-2">Missing from the calculation:</p>
                      <ul className="mt-1 list-disc space-y-1 pl-5">
                        {missingNutritionRows(nutritionFoods, nutritionResult).map((food) => (
                          <li key={food.id}>
                            <strong>{food.query || "Unnamed food"}</strong>
                            {food.fdcId === null ? " — needs a USDA food selection" :
                              !(Number(food.grams) > 0) ? " — needs a portion weight" : " — not included in this calculation"}
                          </li>
                        ))}
                      </ul>
                      <p className="mt-2">Select missing USDA records or enter weights, then recalculate.</p>
                    </div>
                  )}

                  {quickPreviewNote && (
                    <p role="status" className="mt-3 rounded-xl border border-amber-300 bg-amber-50 p-4 text-sm font-semibold leading-6 text-amber-950">
                      {quickPreviewNote}
                    </p>
                  )}
                  <p className="mt-1 text-sm text-slate-500">
                    Calculated for {nutritionResult.total_grams.toFixed(1)} g across included food portions.
                    Estimates are not measurements.
                  </p>
                  {nutritionResult.status === "partial" && (
                    <p role="status" className="mt-3 rounded-xl bg-amber-50 p-4 text-sm text-amber-800">
                      Some selected USDA records are missing nutrients. Missing values and their totals
                      are shown as unavailable rather than assuming zero.
                    </p>
                  )}
                  <div className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                    {([
                      ["Calories", "calories", "kcal"],
                      ["Protein", "protein_g", "g"],
                      ["Carbohydrates", "carbs_g", "g"],
                      ["Fat", "fat_g", "g"],
                    ] as const).map(([label, key, unit]) => (
                      <div key={key} className="rounded-2xl border border-emerald-100 bg-emerald-50 p-4">
                        <p className="text-xs font-semibold uppercase tracking-wide text-emerald-800">{label}</p>
                        <p className="mt-2 text-xl font-bold text-slate-900">
                          {showNutrient(nutritionResult.totals[key], unit)}
                        </p>
                      </div>
                    ))}
                  </div>

                  <div className="mt-5 overflow-x-auto rounded-xl border border-slate-200">
                    <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
                      <thead className="bg-slate-50 text-xs uppercase text-slate-600">
                        <tr>
                          <th className="px-3 py-3">Food / USDA match</th>
                          <th className="px-3 py-3">Portion</th>
                          <th className="px-3 py-3">Calories</th>
                          <th className="px-3 py-3">Protein</th>
                          <th className="px-3 py-3">Carbs</th>
                          <th className="px-3 py-3">Fat</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 bg-white">
                        {nutritionResult.items.map((item, index) => (
                          <tr key={`${item.fdc_id}-${index}`}>
                            <td className="px-3 py-3 align-top">
                              <p className="font-semibold text-slate-900">{item.food_name}</p>
                              <p className="mt-1 max-w-xs text-xs text-slate-500">
                                {item.usda_description} (FDC {item.fdc_id})
                              </p>
                            </td>
                            <td className="whitespace-nowrap px-3 py-3 align-top">{item.grams.toFixed(1)} g</td>
                            <td className="whitespace-nowrap px-3 py-3 align-top">{showNutrient(item.nutrients.calories, "kcal")}</td>
                            <td className="whitespace-nowrap px-3 py-3 align-top">{showNutrient(item.nutrients.protein_g, "g")}</td>
                            <td className="whitespace-nowrap px-3 py-3 align-top">{showNutrient(item.nutrients.carbs_g, "g")}</td>
                            <td className="whitespace-nowrap px-3 py-3 align-top">{showNutrient(item.nutrients.fat_g, "g")}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <p className="mt-4 text-xs leading-5 text-slate-500">
                    Source: USDA FoodData Central. Nutrition is approximate, depends on the
                    selected food record and portion weights, and is not a laboratory measurement.
                  </p>
                </div>
              )}
            </section>
          )}
        </section>

        {/* Footer */}
        <footer className="mt-8 text-center text-xs text-slate-400">
          PlateVision AI — React + TypeScript + Python
        </footer>
      </main>
    </div>
  );
}

export default App;
