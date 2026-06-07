import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class CarDataset(Dataset):
    def __init__(
        self, csv_path: Path, images_dir: Path, image_size: int = 384, is_train: bool = True
    ):
        self.images_dir = Path(images_dir)
        self.image_size = image_size
        self.is_train = is_train

        self.samples = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.samples.append(
                    {
                        "path": self.images_dir.parent / row["filename"],
                        "label": int(row["label_id"]),
                    }
                )

        if is_train:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((image_size, image_size)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    transforms.RandomErasing(p=0.1),
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((image_size, image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        try:
            img = Image.open(sample["path"]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (self.image_size, self.image_size), (128, 128, 128))
        img_tensor = self.transform(img)
        label = torch.tensor(sample["label"], dtype=torch.long)
        return img_tensor, label
