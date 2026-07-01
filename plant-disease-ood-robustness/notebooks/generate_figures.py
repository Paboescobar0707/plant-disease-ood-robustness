"""Generates the two figures typically included alongside Table 1:
  1. Accuracy-vs-perturbation-intensity degradation curve
  2. A grid of example images under each perturbation, for qualitative
     inspection of failure modes (Section 4.3).

Usage:
    python notebooks/generate_figures.py --config configs/config.yaml \
        --checkpoint results/checkpoints/resnet18_best.pt
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from src.dataset import build_datasets, renormalize, unnormalize
from src.model import build_resnet18
from src.perturbations import add_gaussian_noise, combined_perturbation, contrast_shift, motion_blur
from src.utils import get_device, load_config, set_seed


def plot_degradation_curve(csv_path: Path, out_path: Path) -> None:
    names, accs = [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            names.append(row["perturbation"])
            accs.append(float(row["val_accuracy_pct"]))

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(range(len(names)), accs, color="#4C72B0")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title("ResNet-18 Accuracy Under OOD Perturbations")
    ax.axhline(accs[0], color="gray", linestyle="--", linewidth=1, label="Clean baseline")
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Saved -> {out_path}")


def plot_example_grid(cfg: dict, out_path: Path) -> None:
    _, val_ds = build_datasets(cfg)
    loader = DataLoader(val_ds, batch_size=1, shuffle=True)
    images, _ = next(iter(loader))
    pixel = unnormalize(images).clamp(0.0, 1.0)

    p_cfg = cfg["perturbations"]
    variants = {
        "Clean": pixel,
        "Gaussian Noise": add_gaussian_noise(pixel, p_cfg["gaussian_noise"]["sigmas"][-1]),
        "Motion Blur": motion_blur(pixel, p_cfg["motion_blur"]["kernel_sizes"][-1]),
        "Contrast Shift": contrast_shift(pixel, p_cfg["contrast_shift"]["scales"][0]),
        "Combined": combined_perturbation(
            pixel,
            p_cfg["combined"]["gaussian_sigma"],
            p_cfg["combined"]["motion_blur_kernel"],
            p_cfg["combined"]["contrast_scale"],
        ),
    }

    fig, axes = plt.subplots(1, len(variants), figsize=(3 * len(variants), 3.2))
    for ax, (name, img) in zip(axes, variants.items()):
        ax.imshow(img[0].permute(1, 2, 0).cpu().numpy())
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Saved -> {out_path}")


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["data"]["seed"])

    figures_dir = Path(cfg["evaluation"]["figures_dir"])
    table_csv = Path(cfg["evaluation"]["table_csv"])

    if table_csv.exists():
        plot_degradation_curve(table_csv, figures_dir / "degradation_curve.png")
    else:
        print(f"[skip] {table_csv} not found — run src/evaluate.py first.")

    try:
        plot_example_grid(cfg, figures_dir / "perturbation_examples.png")
    except FileNotFoundError as e:
        print(f"[skip] example grid: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
