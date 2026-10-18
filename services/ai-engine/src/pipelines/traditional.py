from pathlib import Path

import timm
import torch
from PIL import Image
from ultralytics import YOLO


class TraditionalPipeline:
    def __init__(self, device: str = "cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.detector = YOLO("yolov10x.pt")
        self.classifier = timm.create_model(
            "tf_efficientnetv2_l",
            pretrained=True,
            num_classes=66,
        )

        self._load_finetuned_weights()

        self.classifier.to(self.device).eval()
        self.idx_to_car = self._build_class_map()

    def _load_finetuned_weights(self):
        weights_dir = Path(__file__).resolve().parents[2] / "training" / "weights"
        weights_path = weights_dir / "efficientnetv2_l_cars.pth"

        if not weights_path.exists():
            self.fine_tuned = False
            return

        try:
            state_dict = torch.load(weights_path, map_location=self.device)
            self.classifier.load_state_dict(state_dict)
            self.fine_tuned = True
        except Exception:
            self.fine_tuned = False

    def _build_class_map(self) -> dict[int, tuple[str, str]]:
        cars = [
            ("Audi", "A3"),
            ("Audi", "A4"),
            ("Audi", "A5"),
            ("Audi", "A6"),
            ("Audi", "A8"),
            ("Audi", "Q5"),
            ("Audi", "Q7"),
            ("Audi", "TT"),
            ("BMW", "1 Series"),
            ("BMW", "3 Series"),
            ("BMW", "5 Series"),
            ("BMW", "7 Series"),
            ("BMW", "X3"),
            ("BMW", "X5"),
            ("BMW", "X6"),
            ("Mercedes-Benz", "C-Class"),
            ("Mercedes-Benz", "E-Class"),
            ("Mercedes-Benz", "S-Class"),
            ("Mercedes-Benz", "A-Class"),
            ("Mercedes-Benz", "GLC"),
            ("Mercedes-Benz", "GLE"),
            ("Volkswagen", "Golf"),
            ("Volkswagen", "Passat"),
            ("Volkswagen", "Polo"),
            ("Volkswagen", "Tiguan"),
            ("Volkswagen", "Touran"),
            ("Toyota", "Corolla"),
            ("Toyota", "Camry"),
            ("Toyota", "RAV4"),
            ("Toyota", "Yaris"),
            ("Toyota", "Avensis"),
            ("Ford", "Focus"),
            ("Ford", "Fiesta"),
            ("Ford", "Kuga"),
            ("Ford", "Mondeo"),
            ("Ford", "Mustang"),
            ("Opel", "Astra"),
            ("Opel", "Corsa"),
            ("Opel", "Insignia"),
            ("Opel", "Mokka"),
            ("Opel", "Zafira"),
            ("Renault", "Clio"),
            ("Renault", "Megane"),
            ("Renault", "Captur"),
            ("Renault", "Scenic"),
            ("Renault", "Talisman"),
            ("Skoda", "Octavia"),
            ("Skoda", "Superb"),
            ("Skoda", "Fabia"),
            ("Skoda", "Kodiaq"),
            ("Skoda", "Karoq"),
            ("Hyundai", "i30"),
            ("Hyundai", "Tucson"),
            ("Hyundai", "Santa Fe"),
            ("Hyundai", "Elantra"),
            ("Hyundai", "Kona"),
            ("Kia", "Ceed"),
            ("Kia", "Sportage"),
            ("Kia", "Sorento"),
            ("Kia", "Picanto"),
            ("Kia", "Stonic"),
            ("Peugeot", "208"),
            ("Peugeot", "308"),
            ("Peugeot", "3008"),
            ("Peugeot", "5008"),
            ("Peugeot", "508"),
        ]
        return {i: cars[i] for i in range(len(cars))}

    def predict(self, image: Image.Image):
        det_results = self.detector(image, classes=[2, 3, 5, 7], conf=0.25, verbose=False)[0]
        if not det_results.boxes:
            return "unknown", "unknown", 0.0, None

        bbox = det_results.boxes.xyxy[0].cpu().tolist()
        car_crop = image.crop(bbox)

        max_side = max(car_crop.size)
        squared_image = Image.new("RGB", (max_side, max_side), (128, 128, 128))
        offset = ((max_side - car_crop.size[0]) // 2, (max_side - car_crop.size[1]) // 2)
        squared_image.paste(car_crop, offset)

        transform = timm.data.create_transform(
            **timm.data.resolve_model_data_config(self.classifier),
        )
        input_tensor = transform(squared_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.classifier(input_tensor)
            probs = torch.softmax(logits, dim=1)
            confidence, idx = probs.max(1)

        make, model = self.idx_to_car.get(int(idx.item()), ("unknown", "unknown"))
        return make, model, confidence.item(), bbox
