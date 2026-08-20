#!/usr/bin/env python3
"""
Classify pet facial expressions for FOREIGN inputs -- images the model never
saw during training. Loads the checkpoint saved by train.py.

Usage:
    python predict.py                        # classify every image in ./samples
    python predict.py --input some_image.jpg
    python predict.py --input some_folder
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from PIL import Image
from torchvision import models, transforms

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict pet facial expressions.")
    p.add_argument("--model", type=Path, default=Path("model.pt"))
    p.add_argument("--input", type=Path, default=Path("samples"),
                   help="An image file or a folder of images.")
    return p.parse_args()


def load_checkpoint(path: Path, device: torch.device) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found -- run train.py first.")
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # older torch without the weights_only argument
        return torch.load(path, map_location=device)


def build_model(checkpoint: dict) -> nn.Module:
    # Rebuild the EXACT training-time architecture, then load the weights.
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, int(checkpoint["hidden"])),
        nn.ReLU(),
        nn.Linear(int(checkpoint["hidden"]), len(checkpoint["class_names"])),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_dir():
        images = sorted(p for p in input_path.iterdir()
                        if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not images:
            raise FileNotFoundError(f"No images found in {input_path}")
        return images
    if input_path.is_file():
        return [input_path]
    raise FileNotFoundError(f"Input not found: {input_path}")


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = load_checkpoint(args.model, device)
    class_names = checkpoint["class_names"]
    model = build_model(checkpoint).to(device)

    # Same preprocessing the model was validated with (stored in the checkpoint).
    image_size = int(checkpoint.get("image_size", 224))
    transform = transforms.Compose([
        transforms.Resize(int(image_size * 256 / 224)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(checkpoint.get("mean", [0.485, 0.456, 0.406]),
                             checkpoint.get("std", [0.229, 0.224, 0.225])),
    ])

    print(f"Model classes: {', '.join(class_names)} "
          f"(best val accuracy at training time: "
          f"{checkpoint.get('best_val_accuracy', 0):.2%})\n")

    for path in collect_images(args.input):
        with Image.open(path) as img:
            tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)
        with torch.inference_mode():
            probabilities = torch.softmax(model(tensor), dim=1)[0]
        confidence, index = probabilities.max(0)
        ranked = ", ".join(f"{class_names[i]} {probabilities[i]:.1%}"
                           for i in probabilities.argsort(descending=True))
        print(f"{path.name}: {class_names[index]} ({confidence:.1%})   [{ranked}]")


if __name__ == "__main__":
    main()
