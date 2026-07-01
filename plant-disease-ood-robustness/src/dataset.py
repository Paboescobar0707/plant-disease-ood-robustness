"""Dataset utilities: builds train/val ImageFolder-style splits with
ImageNet normalization, matching Section 3.1 of the work sample.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class TomatoLeafDataset(Dataset):
    """Simple folder-per-class dataset: root/<class_name>/*.jpg"""

    def __init__(
        self,
        samples: List[Tuple[Path, int]],
        classes: List[str],
        transform: Optional[Callable] = None,
    ):
        self.samples = samples
        self.classes = classes
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def _index_folder(root: Path, classes: List[str]) -> List[Tuple[Path, int]]:
    samples = []
    for class_idx, class_name in enumerate(classes):
        class_dir = root / class_name
        if not class_dir.exists():
            raise FileNotFoundError(
                f"Expected class folder '{class_dir}' not found. "
                f"Run scripts/download_dataset.py first, or check config.data.raw_dir."
            )
        for img_path in sorted(class_dir.glob("*.*")):
            samples.append((img_path, class_idx))
    return samples


def build_transforms(image_size: int):
    train_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, eval_tf


def build_datasets(cfg: dict) -> Tuple[TomatoLeafDataset, TomatoLeafDataset]:
    """Builds (train_dataset, val_dataset) from cfg['data']."""
    data_cfg = cfg["data"]
    root = Path(data_cfg["raw_dir"])
    classes = data_cfg["classes"]

    all_samples = _index_folder(root, classes)
    if len(all_samples) == 0:
        raise RuntimeError(f"No images found under {root}. Did you run the download script?")

    rng = random.Random(data_cfg.get("seed", 42))
    rng.shuffle(all_samples)

    split_idx = int(len(all_samples) * data_cfg["train_split"])
    train_samples = all_samples[:split_idx]
    val_samples = all_samples[split_idx:]

    train_tf, eval_tf = build_transforms(data_cfg["image_size"])

    train_ds = TomatoLeafDataset(train_samples, classes, transform=train_tf)
    val_ds = TomatoLeafDataset(val_samples, classes, transform=eval_tf)
    return train_ds, val_ds


def unnormalize(tensor: torch.Tensor) -> torch.Tensor:
    """Inverts ImageNet normalization; useful before applying pixel-space
    perturbations (Gaussian noise / blur / contrast) which are defined on
    a [0, 1] image, then re-normalizes."""
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor.device).view(1, 3, 1, 1)
    return tensor * std + mean


def renormalize(tensor: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor.device).view(1, 3, 1, 1)
    return (tensor - mean) / std
