"""FGSM and PGD adversarial example generation, used for adversarial
training (Section 5.2) to defend against physical adversarial patches and to
smooth decision boundaries so they generalize better to non-adversarial
environmental noise.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def fgsm_attack(
    model: nn.Module,
    criterion: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Single-step Fast Gradient Sign Method."""
    images = images.clone().detach().requires_grad_(True)
    outputs = model(images)
    loss = criterion(outputs, labels)
    grad = torch.autograd.grad(loss, images)[0]
    perturbed = images + epsilon * grad.sign()
    perturbed = torch.clamp(perturbed, 0.0, 1.0)
    return perturbed.detach()


def pgd_attack(
    model: nn.Module,
    criterion: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    alpha: float,
    steps: int,
) -> torch.Tensor:
    """Projected Gradient Descent: iterative FGSM with projection back into
    the epsilon-ball around the original image."""
    original = images.clone().detach()
    perturbed = images.clone().detach()

    for _ in range(steps):
        perturbed.requires_grad_(True)
        outputs = model(perturbed)
        loss = criterion(outputs, labels)
        grad = torch.autograd.grad(loss, perturbed)[0]

        perturbed = perturbed.detach() + alpha * grad.sign()
        delta = torch.clamp(perturbed - original, min=-epsilon, max=epsilon)
        perturbed = torch.clamp(original + delta, 0.0, 1.0).detach()

    return perturbed
