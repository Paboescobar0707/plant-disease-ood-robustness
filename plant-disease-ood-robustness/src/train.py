"""Trains the ResNet-18 baseline (Section 3.2). Optionally trains
adversarially with FGSM/PGD (Section 5.2) when adversarial_train.enabled is
set in the config.

Usage:
    python -m src.train --config configs/config.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.adversarial import fgsm_attack, pgd_attack
from src.dataset import build_datasets
from src.model import build_resnet18
from src.utils import get_device, load_config, set_seed


def evaluate(model, loader, device) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / max(total, 1)


def train(cfg_path: str) -> None:
    cfg = load_config(cfg_path)
    set_seed(cfg["data"]["seed"])
    device = get_device(cfg["train"]["device"])
    print(f"Using device: {device}")

    train_ds, val_ds = build_datasets(cfg)
    train_loader = DataLoader(
        train_ds, batch_size=cfg["data"]["batch_size"], shuffle=True,
        num_workers=cfg["data"]["num_workers"],
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["data"]["batch_size"], shuffle=False,
        num_workers=cfg["data"]["num_workers"],
    )
    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    model = build_resnet18(
        num_classes=cfg["model"]["num_classes"],
        pretrained=cfg["model"]["pretrained"],
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    criterion = nn.CrossEntropyLoss()

    adv_cfg = cfg.get("adversarial_train", {})
    adv_enabled = adv_cfg.get("enabled", False)
    if adv_enabled:
        print(f"Adversarial training enabled: method={adv_cfg['method']}")

    ckpt_dir = Path(cfg["train"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc = 0.0
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        model.train()
        running_loss = 0.0
        for step, (images, labels) in enumerate(train_loader, start=1):
            images, labels = images.to(device), labels.to(device)

            if adv_enabled:
                if adv_cfg["method"] == "fgsm":
                    images = fgsm_attack(model, criterion, images, labels, adv_cfg["epsilon"])
                elif adv_cfg["method"] == "pgd":
                    images = pgd_attack(
                        model, criterion, images, labels,
                        epsilon=adv_cfg["epsilon"],
                        alpha=adv_cfg["pgd_alpha"],
                        steps=adv_cfg["pgd_steps"],
                    )
                else:
                    raise ValueError(f"Unknown adversarial method: {adv_cfg['method']}")

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if step % cfg["train"]["log_every"] == 0:
                print(f"epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss {running_loss / step:.4f}")

        val_acc = evaluate(model, val_loader, device)
        print(f"[epoch {epoch}] val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), ckpt_dir / "resnet18_best.pt")
            print(f"  -> saved new best checkpoint (val_acc={val_acc:.4f})")

    torch.save(model.state_dict(), ckpt_dir / "resnet18_last.pt")
    print(f"Training complete. Best val_acc={best_val_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()
    train(args.config)
