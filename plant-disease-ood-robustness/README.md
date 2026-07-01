# Plant Disease OOD Robustness

Empirical evaluation of out-of-distribution (OOD) robustness in a ResNet-18
classifier trained on the PlantVillage dataset for tomato leaf disease
detection. This repo implements the full pipeline described in the
accompanying technical work sample: baseline training, three synthetic
environmental perturbation operators (Gaussian noise, motion blur, contrast
shift), OOD evaluation reproducing Table 1, adversarial (FGSM/PGD) training,
and MC-Dropout uncertainty estimation for a safe fallback behavior.

## Why this matters (AI Safety framing)

Deep vision models deployed on robotic weeders, UAVs, and automated
sprayers make high-stakes decisions (chemical application, pathogen
quarantine calls) under real field conditions — dust, vibration, glare —
that look nothing like curated lab datasets. This project quantifies how
much a standard agricultural CNN degrades under those conditions and
implements mitigations (robust training, uncertainty-gated fallback) as a
concrete instance of distributional-shift safety work.

## Project structure

```
plant-disease-ood-robustness/
├── configs/
│   └── config.yaml          # all hyperparameters & perturbation settings
├── scripts/
│   └── download_dataset.py  # pulls the Tomato subset of PlantVillage
├── src/
│   ├── dataset.py           # ImageFolder-style dataset + train/val split
│   ├── model.py             # ResNet-18 (+ MC-Dropout variant)
│   ├── perturbations.py     # Gaussian noise / motion blur / contrast shift
│   ├── adversarial.py       # FGSM / PGD attack generation
│   ├── uncertainty.py       # MC Dropout predictive entropy + fallback flag
│   ├── train.py             # baseline (or adversarial) training loop
│   └── evaluate.py          # reproduces Table 1 (clean vs. perturbed acc.)
├── notebooks/
│   └── generate_figures.py  # degradation bar chart + example image grid
├── results/                 # checkpoints, table1_robustness.csv, figures/
├── requirements.txt
└── configs/config.yaml
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

All commands below assume you run them **from the repo root** (so that the
`src` package resolves). `src/train.py` and `src/evaluate.py` are already
invoked as modules (`python -m src.train`, works out of the box).
`notebooks/generate_figures.py` is a plain script, so run it as
`PYTHONPATH=. python notebooks/generate_figures.py ...` (shown below).

## 1. Download the data

```bash
python scripts/download_dataset.py --out data/raw
```

This clones the public `spMohanty/PlantVillage-Dataset` mirror and keeps
only the 5 tomato classes used in this study. If you already have
PlantVillage locally, just point `data.raw_dir` in `configs/config.yaml` at
a folder containing one subfolder per class (see the 5 class names in the
config) and skip this step.

## 2. Train the baseline model

```bash
python -m src.train --config configs/config.yaml
```

Trains a pretrained ResNet-18 with Adam (`lr=1e-4`, `weight_decay=1e-5`) and
cross-entropy loss. Saves `results/checkpoints/resnet18_best.pt`.

To reproduce the adversarially-trained variant discussed in Section 5.2,
set `adversarial_train.enabled: true` (and choose `fgsm` or `pgd`) in
`configs/config.yaml` before training.

## 3. Evaluate OOD robustness (reproduces Table 1)

```bash
python -m src.evaluate --config configs/config.yaml \
    --checkpoint results/checkpoints/resnet18_best.pt
```

Evaluates the model on clean validation data and under each perturbation
regime (Gaussian noise at two severities, motion blur at two kernel sizes,
contrast reduction, and a combined worst-case perturbation), printing and
saving `results/table1_robustness.csv`.

## 4. Generate figures

```bash
PYTHONPATH=. python notebooks/generate_figures.py --config configs/config.yaml \
    --checkpoint results/checkpoints/resnet18_best.pt
```

Produces `results/figures/degradation_curve.png` (accuracy per perturbation)
and `results/figures/perturbation_examples.png` (qualitative image grid).

## Uncertainty-gated fallback (Section 5.3)

`src/uncertainty.py` implements MC-Dropout predictive entropy. In a
deployment loop, `flag_high_uncertainty()` can be used to halt actuation
(e.g. pause a sprayer) and request human oversight whenever entropy exceeds
`uncertainty.entropy_flag_threshold` in the config, rather than acting on an
overconfident point prediction under severe OOD input.

## Notes on reproducibility

- All perturbation intensities, split ratios, and training hyperparameters
  live in `configs/config.yaml` — no magic numbers in the code.
- `src/perturbations.py` operates in raw `[0, 1]` pixel space and is
  round-tripped around ImageNet normalization automatically
  (`dataset.unnormalize` / `dataset.renormalize`), so perturbation
  intensities are physically interpretable regardless of the normalization
  used for training.
- Random seeds are fixed (`data.seed`) for the train/val split and for
  perturbation sampling reproducibility, though exact numbers will still
  vary slightly by hardware/PyTorch version.

## Citation / context

This code accompanies a technical work sample on OOD robustness as a
core AI-safety property for physical, vision-driven agricultural systems.
