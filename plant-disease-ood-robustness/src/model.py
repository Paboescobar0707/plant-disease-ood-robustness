"""ResNet-18 classifier, pretrained on ImageNet and fine-tuned on the
5-class Tomato subset (Section 3.2). Also provides an MC-Dropout variant
used for the uncertainty-estimation fallback discussed in Section 5.3.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def build_resnet18(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


class ResNet18MCDropout(nn.Module):
    """Wraps ResNet-18 with a dropout layer before the classification head so
    that Monte Carlo Dropout can be used at inference time to estimate
    predictive uncertainty (Section 5.3)."""

    def __init__(self, num_classes: int, pretrained: bool = True, dropout_p: float = 0.3):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.dropout = nn.Dropout(p=dropout_p)
        self.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        features = self.dropout(features)
        return self.classifier(features)


def enable_mc_dropout(model: nn.Module) -> None:
    """Keeps Dropout layers in train() mode while the rest of the model
    stays in eval() mode — required for MC Dropout sampling at test time."""
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()
