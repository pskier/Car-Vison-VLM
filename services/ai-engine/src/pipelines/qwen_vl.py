import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2_5_VLForConditionalGeneration,
)

from src.postprocessing.alias_map import normalize_make, normalize_model
from src.postprocessing.parse_utils import clean_response, parse_brand, parse_model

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


class QwenVLPipeline:
    def __init__(self, device: str = "cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-7B-Instruct",
            quantization_config=quant_config,
            device_map="auto",
            torch_dtype=torch.float16,
        )
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(
            "Qwen/Qwen2.5-VL-7B-Instruct",
            min_pixels=256 * 28 * 28,
            max_pixels=1280 * 28 * 28,
        )

    def _ask(self, image: Image.Image, prompt: str) -> tuple[str, float]:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        image_inputs, _ = process_vision_info(messages)

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                temperature=None,
                output_scores=True,
                return_dict_in_generate=True,
            )

        input_len = len(inputs.input_ids[0])
        generated_ids = out.sequences[0][input_len:]
        output = self.processor.decode(generated_ids, skip_special_tokens=True)
        confidence = self._generation_confidence(out.scores, generated_ids)
        return clean_response(output), confidence

    def _generation_confidence(self, scores, generated_ids) -> float:
        if not scores:
            return 0.0
        probs = []
        for score, token_id in zip(scores, generated_ids, strict=False):
            probs.append(torch.softmax(score[0], dim=0)[token_id].item())
        return sum(probs) / len(probs) if probs else 0.0

    def predict(self, image: Image.Image):
        answer, confidence = self._ask(image, PROMPT_V3)

        print("\n--- SUROWA ODPOWIEDŹ QWEN2.5-VL ---")
        print(answer)
        print("-------------------------------------\n")

        brand = parse_brand(answer)
        model = parse_model(answer)

        brand = normalize_make(brand)
        if brand == "unknown":
            return "unknown", "unknown", 0.0

        model = normalize_model(model, brand)
        return brand, model, confidence
