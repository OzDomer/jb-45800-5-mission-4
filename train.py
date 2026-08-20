#!/usr/bin/env python3
"""
Train a pet facial-expression classifier (Angry / Other / Sad / happy).

Architecture: ResNet-18 pretrained on ImageNet with the backbone FROZEN --
only a small classification head is trained on top of the extracted features.
This is a deliberately modest baseline; calibration happens in later branches
(more epochs, a bigger head, unfreezing the backbone).

Usage:
    python train.py                    # defaults: ./data, 3 epochs, 16-neuron head
    python train.py --epochs 10 --hidden 256 --unfreeze
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from torchvision.models import ResNet18_Weights

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the pet expression classifier.")
    p.add_argument("--data_dir", type=Path, default=Path("data"),
                   help="Folder with one sub-folder per class.")
    p.add_argument("--output", type=Path, default=Path("model.pt"))
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--hidden", type=int, default=16,
                   help="Neurons in the classification head's hidden layer.")
    p.add_argument("--unfreeze", action="store_true", default=True,
                   help="Also fine-tune the ResNet backbone (default: frozen).")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--val_split", type=float, default=0.2)
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_model(hidden: int, num_classes: int, unfreeze: bool) -> nn.Module:
    # Pretrained ResNet-18 body = a ready-made image feature extractor.
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    # Partial freeze: trust ImageNet's low/mid-level features (conv1..layer3)
    # as-is, and fine-tune only the last block (layer4) + the head. Fewer
    # trainable parameters = less capacity to overfit a small dataset, and
    # backward passes are cheaper because gradients stop at layer4.
    for name, param in model.named_parameters():
        if not name.startswith("layer4"):
            param.requires_grad = False
    # Swap the 1000-class ImageNet head for our own small head.
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, hidden),
        nn.ReLU(),
        nn.Linear(hidden, num_classes),
    )
    return model


def make_datasets(data_dir: Path, image_size: int, val_split: float, seed: int):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(image_size * 256 / 224)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    # Two ImageFolder instances over the same files (augmented vs clean
    # transforms), split by shared per-class (stratified) indices.
    train_base = datasets.ImageFolder(data_dir, transform=train_tf)
    val_base = datasets.ImageFolder(data_dir, transform=eval_tf)

    by_class: dict[int, list[int]] = {}
    for idx, label in enumerate(train_base.targets):
        by_class.setdefault(label, []).append(idx)

    rng = random.Random(seed)
    train_idx, val_idx = [], []
    for indices in by_class.values():
        rng.shuffle(indices)
        n_val = max(1, round(len(indices) * val_split))
        val_idx.extend(indices[:n_val])
        train_idx.extend(indices[n_val:])
    rng.shuffle(train_idx)

    return Subset(train_base, train_idx), Subset(val_base, val_idx), train_base.classes


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss_sum += criterion(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return loss_sum / max(total, 1), correct / max(total, 1)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds, val_ds, class_names = make_datasets(
        args.data_dir, args.image_size, args.val_split, args.seed)
    print(f"Classes ({len(class_names)}): {', '.join(class_names)}")
    print(f"Training images: {len(train_ds)} | Validation images: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    model = build_model(args.hidden, len(class_names), args.unfreeze).to(device)
    print(f"Backbone: partial fine-tune (layer4 + head only) | "
          f"head hidden neurons: {args.hidden}")

    criterion = nn.CrossEntropyLoss()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=args.lr)

    best_val_acc = -1.0
    train_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        run_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_loss, train_acc = run_loss / total, correct / total
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        epoch_seconds = time.perf_counter() - epoch_start
        print(f"Epoch {epoch:02d}/{args.epochs} | "
              f"train loss {train_loss:.4f} | train acc {train_acc:.2%} | "
              f"val loss {val_loss:.4f} | val acc {val_acc:.2%} | {epoch_seconds:.0f}s")

        # Keep only the best-validation snapshot -- that IS "the model".
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "architecture": "resnet18",
                "hidden": args.hidden,
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "image_size": args.image_size,
                "mean": IMAGENET_MEAN,
                "std": IMAGENET_STD,
                "best_val_accuracy": best_val_acc,
            }, args.output)
            print(f"  Saved new best model -> {args.output}")

    print(f"\nBest validation accuracy: {best_val_acc:.2%}")
    print(f"Model saved to: {args.output}")
    print(f"Total training time: {(time.perf_counter() - train_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
