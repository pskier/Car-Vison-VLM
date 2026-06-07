import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.postprocessing.alias_map import normalize_make, normalize_model
from src.postprocessing.parse_utils import (
    BRAND_MODELS,
    PROMPT_BRAND_ONLY,
    PROMPT_MODEL_CONSTRAINED_TEMPLATE,
    clean_response,
    parse_brand,
    parse_model,
)

PROMPT_V3 = (
    "Analyze this car image carefully, step by step:\n\n"
    "Step 1 — Describe the car: what body shape is it (sedan, hatchback, SUV, wagon, coupe), "
    "how large does it appear (small/medium/large), what does the grille look like, "
    "what shape are the headlights, and what badges or emblems do you see?\n\n"
    "Step 2 — Based on the body shape, grille design, and badges, identify the car brand (manufacturer).\n\n"
    "Step 3 — Using the brand, body size, and body style, identify the specific model name.\n\n"
    "Respond ONLY in this format:\n"
    "Brand: <car_brand>\n"
    "Model: <full_model_name>\n\n"
    "IMPORTANT: Write full model names like 'A3', '3 Series', 'C-Class', 'Golf', 'Corolla', "
    "'Astra', 'Octavia', 'i30', 'Ceed', '208'. Never write single letters or vague descriptions."
)


class MultimodalPipeline:
    def __init__(self, device: str = "cuda", two_step: bool = False):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(
            "vikhyatk/moondream2",
            trust_remote_code=True,
            dtype=torch.float16,
        ).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained("vikhyatk/moondream2")
        self.two_step = two_step

    def _ask(self, image: Image.Image, prompt: str) -> str:
        with torch.no_grad():
            answer = self.model.answer_question(image, prompt, self.tokenizer)
        return clean_response(answer)

    def _predict_single(self, image: Image.Image) -> tuple[str, str]:
        answer = self._ask(image, PROMPT_V3)

        print("\n--- SUROWA ODPOWIEDŹ MOONDREAM2 (single) ---")
        print(answer)
        print("----------------------------------------------\n")

        brand = parse_brand(answer)
        model = parse_model(answer)

        brand = normalize_make(brand)
        if brand == "unknown":
            return "unknown", "unknown"

        model = normalize_model(model, brand)
        return brand, model

    def _predict_two_step(self, image: Image.Image) -> tuple[str, str]:
        step1 = self._ask(image, PROMPT_BRAND_ONLY)

        print("\n--- MOONDREAM2 step 1 (brand) ---")
        print(step1)
        print("----------------------------------\n")

        brand = parse_brand(step1)
        brand = normalize_make(brand)

        if brand == "unknown":
            return "unknown", "unknown"

        if brand not in BRAND_MODELS:
            return brand, "unknown"

        model_list = BRAND_MODELS[brand]
        prompt_step2 = PROMPT_MODEL_CONSTRAINED_TEMPLATE.format(brand=brand, model_list=model_list)
        step2 = self._ask(image, prompt_step2)

        print(f"\n--- MOONDREAM2 step 2 (model for {brand}) ---")
        print(step2)
        print("----------------------------------------------\n")

        model = parse_model(step2)
        model = normalize_model(model, brand)
        return brand, model

    def predict(self, image: Image.Image):
        if self.two_step:
            make, model = self._predict_two_step(image)
        else:
            make, model = self._predict_single(image)

        confidence = 0.0 if make.lower() == "unknown" else 1.0
        return make, model, confidence
