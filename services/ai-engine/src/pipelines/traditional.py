"""Pipeline tradycyjny: YOLOv10x (detekcja) + EfficientNetV2-L (klasyfikacja, fine-tuned)."""

from __future__ import annotations

import json
import logging

import timm
import torch
from PIL import Image
from ultralytics import YOLO

from src.classes import class_list
from src.engine_types import EngineOutput
from src.preprocessing import crop_to_square, select_box
from src.settings import Settings

log = logging.getLogger(__name__)

VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck (COCO)
DET_CONF = 0.25
MODEL_NAME = "tf_efficientnetv2_l"


class TraditionalEngine:
    def __init__(self, settings: Settings, device: str) -> None:
        self.device = device
        self.classes = class_list()
        self._check_class_map(settings)

        self.detector = YOLO("yolov10x.pt")
        self.detector.to(
            self.device
        )  # bez tego wagi YOLO trafiają na GPU dopiero przy 1. zapytaniu

        self.classifier = timm.create_model(
            MODEL_NAME, pretrained=False, num_classes=len(self.classes)
        )
        weights = settings.cnn_weights
        if not weights.exists():
            raise FileNotFoundError(
                f"Brak wag CNN: {weights}. Uruchom training/train.py albo wyłącz pipeline "
                "yolov10x_effnetv2l_ft przez ENABLED_PIPELINES."
            )
        state = torch.load(weights, map_location=self.device, weights_only=True)
        self.classifier.load_state_dict(
            state
        )  # strict: błąd przy niezgodności zamiast cichego fallbacku
        self.classifier.to(self.device).eval()

        data_cfg = timm.data.resolve_model_data_config(self.classifier)
        self.transform = timm.data.create_transform(**data_cfg, is_training=False)

    def _check_class_map(self, settings: Settings) -> None:
        path = settings.weights_dir / "class_map.json"
        if not path.exists():
            return
        saved = json.loads(path.read_text(encoding="utf-8"))
        expected = {str(i): [m, x] for i, (m, x) in enumerate(self.classes)}
        if saved != expected:
            raise RuntimeError(
                "class_map.json przy wagach różni się od classes.json - model był trenowany na innej "
                "kolejności klas. Przetrenuj model albo przywróć zgodną listę klas."
            )

    def warmup(self) -> None:
        self.predict(Image.new("RGB", (640, 480), (120, 120, 120)))

    def detect(self, image: Image.Image) -> list[float] | None:
        res = self.detector(
            image, classes=VEHICLE_CLASSES, conf=DET_CONF, verbose=False, device=self.device
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return None
        boxes = res.boxes.xyxy.cpu().tolist()
        confs = res.boxes.conf.cpu().tolist()
        box = select_box(boxes, confs)
        return [float(v) for v in box] if box is not None else None

    def predict(self, image: Image.Image) -> EngineOutput:
        bbox = self.detect(image)
        crop = crop_to_square(image, bbox)  # brak detekcji -> całe zdjęcie dopełnione do kwadratu
        tensor = self.transform(crop).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probs = torch.softmax(self.classifier(tensor), dim=1)
            confidence, idx = probs.max(1)
        make, model = self.classes[int(idx.item())]
        return EngineOutput(
            make=make,
            model=model,
            confidence=float(confidence.item()),
            bbox=bbox,
            detected=bbox is not None,
        )
