"""Monte Carlo Dropout uncertainty estimation and the resulting
"high-uncertainty flag" fallback logic described in Section 5.3: rather than
forcing a point prediction, the model outputs calibrated uncertainty so a
robotic tractor can halt and request human oversight under severe OOD noise.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

from src.model import enable_mc_dropout


@torch.no_grad()
def mc_dropout_predict(
    model: torch.nn.Module,
    images: torch.Tensor,
    n_passes: int = 20,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Runs n_passes stochastic forward passes with dropout active.

    Returns:
        mean_probs: (B, num_classes) averaged softmax probabilities
        entropy: (B,) predictive entropy in nats, a proxy for uncertainty
    """
    model.eval()
    enable_mc_dropout(model)

    probs_accum = None
    for _ in range(n_passes):
        logits = model(images)
        probs = F.softmax(logits, dim=1)
        probs_accum = probs if probs_accum is None else probs_accum + probs

    mean_probs = probs_accum / n_passes
    entropy = -(mean_probs * torch.log(mean_probs.clamp_min(1e-12))).sum(dim=1)
    return mean_probs, entropy


def flag_high_uncertainty(entropy: torch.Tensor, threshold: float) -> torch.Tensor:
    """Boolean mask: True where the model should defer to a human / halt
    actuation instead of acting on its point prediction."""
    return entropy > threshold
