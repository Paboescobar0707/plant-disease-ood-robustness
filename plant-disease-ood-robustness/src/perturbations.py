"""Synthetic OOD perturbation operators, implementing the three degradation
models defined in Section 2.2 of the work sample:

    1. Additive Gaussian Noise      x' = x + eps,  eps ~ N(0, sigma^2)
    2. Motion Blur                  x' = x * k     (2D convolution with a
                                                     linear kernel of given
                                                     size / angle)
    3. Contrast Shift               x' = mu + alpha * (x - mu)

All operators act on batches of images in [0, 1] pixel space (shape
B x C x H x W). Use dataset.unnormalize / dataset.renormalize to convert
to/from ImageNet-normalized tensors around these calls.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def add_gaussian_noise(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Additive Gaussian noise simulating electronic sensor degeneracy."""
    noise = torch.randn_like(x) * sigma
    return torch.clamp(x + noise, 0.0, 1.0)


def _motion_blur_kernel(kernel_size: int, angle_deg: float, device, dtype) -> torch.Tensor:
    """Builds a normalized 2D line kernel of the given size, oriented at
    angle_deg, approximating linear motion blur from platform vibration."""
    k = torch.zeros((kernel_size, kernel_size), device=device, dtype=dtype)
    center = kernel_size // 2
    angle = math.radians(angle_deg)
    dx, dy = math.cos(angle), math.sin(angle)
    for t in range(-center, center + 1):
        x = int(round(center + t * dx))
        y = int(round(center + t * dy))
        if 0 <= x < kernel_size and 0 <= y < kernel_size:
            k[y, x] = 1.0
    if k.sum() == 0:
        k[center, center] = 1.0
    k = k / k.sum()
    return k


def motion_blur(x: torch.Tensor, kernel_size: int, angle_deg: float = 45.0) -> torch.Tensor:
    """2D convolution with a linear motion-blur kernel (mechanical vibration)."""
    b, c, h, w = x.shape
    kernel = _motion_blur_kernel(kernel_size, angle_deg, x.device, x.dtype)
    kernel = kernel.view(1, 1, kernel_size, kernel_size).repeat(c, 1, 1, 1)
    padding = kernel_size // 2
    blurred = F.conv2d(x, kernel, padding=padding, groups=c)
    # conv can change H/W by 1 depending on parity; crop/pad back to original size
    blurred = F.interpolate(blurred, size=(h, w), mode="bilinear", align_corners=False)
    return torch.clamp(blurred, 0.0, 1.0)


def contrast_shift(x: torch.Tensor, alpha: float) -> torch.Tensor:
    """Global contrast scaling around the per-image mean intensity, simulating
    atmospheric attenuation / cloud cover."""
    mu = x.mean(dim=(1, 2, 3), keepdim=True)
    shifted = mu + alpha * (x - mu)
    return torch.clamp(shifted, 0.0, 1.0)


def combined_perturbation(
    x: torch.Tensor,
    gaussian_sigma: float,
    motion_blur_kernel: int,
    contrast_scale: float,
    angle_deg: float = 45.0,
) -> torch.Tensor:
    """Applies contrast shift -> motion blur -> Gaussian noise in sequence,
    approximating a realistic combined field degradation (Table 1, 'Combined
    Noise' row)."""
    x = contrast_shift(x, contrast_scale)
    x = motion_blur(x, motion_blur_kernel, angle_deg)
    x = add_gaussian_noise(x, gaussian_sigma)
    return x


PERTURBATION_REGISTRY = {
    "gaussian_noise": add_gaussian_noise,
    "motion_blur": motion_blur,
    "contrast_shift": contrast_shift,
    "combined": combined_perturbation,
}
