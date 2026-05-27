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
            torch_dtype=torch.float16,
            device_map=self.device,
        )
        self.tokenizer = AutoTokenizer.from_pretrained("vikhyatk/moondream2")

    def predict(self, image: Image.Image):
        prompt = (
            "Identify the car brand and model in this image. "
            "Respond ONLY in format: "
            "'Brand: <brand>, Model: <model>, Confidence: <0-1>' "
            "If unsure, respond with 'Brand: unknown, Model: unknown, Confidence: 0.0'"
        )

        with torch.no_grad():
            answer = self.model.answer_question(image, prompt, self.tokenizer)

        match = re.search(
            r"Brand:\s*(\w+).*?Model:\s*([\w\s-]+?).*?Confidence:\s*([\d.]+)",
            answer,
            re.DOTALL,
        )
        if match:
            return match.group(1), match.group(2).strip(), float(match.group(3))
        return "unknown", "unknown", 0.0
