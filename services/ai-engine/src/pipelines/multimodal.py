import re

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer


class MultimodalPipeline:
    def __init__(self, device: str = "cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(
            "vikhyatk/moondream2",
            trust_remote_code=True,
            dtype=torch.float16,
        ).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained("vikhyatk/moondream2")

    def predict(self, image: Image.Image):
        prompt = (
            "You are an expert car appraiser. Focus on the car's badges, grille, and headlights. "
            "Identify the car BRAND and full MODEL name. "
            "CRITICAL: Never return a single letter or single number as a model name (e.g., do NOT return 'Model: A' or 'Model: 3'). "
            "You must provide the full designation like 'A3', 'A4', '3 Series', or '5008'.\n\n"
            "Respond strictly in this exact format:\n"
            "Brand: <brand>\nModel: <model>\n\n"
            "Examples:\n"
            "Brand: Audi\nModel: A3\n\n"
            "Brand: Peugeot\nModel: 5008\n\n"
            "Brand: BMW\nModel: 7 Series\n\n"
            "If completely unable to identify, respond exactly with:\n"
            "Brand: unknown\nModel: unknown"
        )

        with torch.no_grad():
            answer = self.model.answer_question(image, prompt, self.tokenizer)

        brand_match = re.search(r"Brand:\s*([^\n\r]+)", answer, re.IGNORECASE)
        model_match = re.search(r"Model:\s*([^\n\r]+)", answer, re.IGNORECASE)

        make = brand_match.group(1).strip() if brand_match else "unknown"
        model = model_match.group(1).strip() if model_match else "unknown"

        make = re.sub(r"[^a-zA-Z0-9\s-]", "", make)
        model = re.sub(r"[^a-zA-Z0-9\s-]", "", model)

        confidence = 0.0 if make.lower() == "unknown" else 1.0

        return make, model, confidence
