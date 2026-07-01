"""Evaluates the trained model under clean conditions and under each OOD
perturbation regime, reproducing Table 1 ("Quantitative classification
degradation of ResNet-18 under different synthetic environmental shifts").

Usage:
    python -m src.evaluate --config configs/config.yaml \
        --checkpoint results/checkpoints/resnet18_best.pt
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.dataset import build_datasets, renormalize, unnormalize
from src.model import build_resnet18
from src.perturbations import add_gaussian_noise, combined_perturbation, contrast_shift, motion_blur
from src.utils import get_device, load_config, set_seed


def _apply_in_pixel_space(images: torch.Tensor, fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    """Perturbations are defined on [0, 1] pixel values; model inputs are
    ImageNet-normalized. This helper round-trips through pixel space."""
    pixel = unnormalize(images).clamp(0.0, 1.0)
    pixel = fn(pixel)
    return renormalize(pixel)


@torch.no_grad()
def run_eval(model, loader, device, perturb_fn=None) -> Tuple[float, float]:
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if perturb_fn is not None:
            images = _apply_in_pixel_space(images, perturb_fn)
        logits = model(images)
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    accuracy = sum(p == l for p, l in zip(all_preds, all_labels)) / max(len(all_labels), 1)
    macro_f1 = f1_score(all_labels, all_preds, average="macro") if all_labels else 0.0
    return accuracy, macro_f1


def build_perturbation_suite(cfg: dict) -> Dict[str, Callable[[torch.Tensor], torch.Tensor]]:
    p_cfg = cfg["perturbations"]
    suite: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {"Clean Baseline": None}

    for sigma in p_cfg["gaussian_noise"]["sigmas"]:
        suite[f"Gaussian Noise (sigma={sigma})"] = (
            lambda x, s=sigma: add_gaussian_noise(x, s)
        )

    angle = p_cfg["motion_blur"]["angle_deg"]
    for k in p_cfg["motion_blur"]["kernel_sizes"]:
        suite[f"Motion Blur (kernel={k})"] = (
            lambda x, k=k, a=angle: motion_blur(x, k, a)
        )

    for scale in p_cfg["contrast_shift"]["scales"]:
        suite[f"Contrast Reduction (alpha={scale})"] = (
            lambda x, s=scale: contrast_shift(x, s)
        )

    combo = p_cfg["combined"]
    suite["Combined Noise"] = (
        lambda x, c=combo: combined_perturbation(
            x, c["gaussian_sigma"], c["motion_blur_kernel"], c["contrast_scale"]
        )
    )
    return suite


def main(config_path: str, checkpoint_path: str) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["data"]["seed"])
    device = get_device(cfg["train"]["device"])

    _, val_ds = build_datasets(cfg)
    val_loader = DataLoader(
        val_ds, batch_size=cfg["data"]["batch_size"], shuffle=False,
        num_workers=cfg["data"]["num_workers"],
    )

    model = build_resnet18(
        num_classes=cfg["model"]["num_classes"],
        pretrained=False,
    ).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    suite = build_perturbation_suite(cfg)

    results_dir = Path(cfg["evaluation"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(cfg["evaluation"]["table_csv"])

    rows = []
    baseline_acc = None
    for name, perturb_fn in suite.items():
        acc, f1 = run_eval(model, val_loader, device, perturb_fn)
        if name == "Clean Baseline":
            baseline_acc = acc
        drop = 0.0 if baseline_acc is None else (acc - baseline_acc) * 100
        print(f"{name:35s} | acc={acc*100:6.2f}% | f1={f1:.3f} | drop={drop:+.1f} pts")
        rows.append({
            "perturbation": name,
            "val_accuracy_pct": round(acc * 100, 1),
            "macro_f1": round(f1, 3),
            "drop_from_baseline_pct": round(drop, 1),
        })

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved Table 1 as CSV -> {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    args = parser.parse_args()
    main(args.config, args.checkpoint)
