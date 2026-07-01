"""
Download the Tomato subset of the PlantVillage dataset.

We pull directly from the public spMohanty/PlantVillage-Dataset GitHub mirror
(no Kaggle account / API key required), then keep only the 5 tomato classes
used in this study:

    Tomato___healthy
    Tomato___Late_blight
    Tomato___Early_blight
    Tomato___Leaf_Mold
    Tomato___Tomato_Yellow_Leaf_Curl_Virus

Usage:
    python scripts/download_dataset.py --out data/raw

If you already have PlantVillage locally, skip this script and just point
`data.raw_dir` in configs/config.yaml at your existing folder — it only needs
to contain one subfolder per class with images inside.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/spMohanty/PlantVillage-Dataset.git"
# The repo stores a color, grayscale and segmented version; we use "color".
SUBDIR_IN_REPO = "raw/color"

TARGET_CLASSES = [
    "Tomato___healthy",
    "Tomato___Late_blight",
    "Tomato___Early_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
]


def run(cmd: list[str]) -> None:
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=str, default="data/raw",
                         help="Destination directory for the filtered dataset.")
    parser.add_argument("--clone-dir", type=str, default="data/_plantvillage_clone",
                         help="Scratch directory used for the temporary git clone.")
    parser.add_argument("--keep-clone", action="store_true",
                         help="Keep the full cloned repo instead of deleting it after filtering.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    clone_dir = Path(args.clone_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not clone_dir.exists():
        try:
            run(["git", "clone", "--depth", "1", REPO_URL, str(clone_dir)])
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            print(f"\nERROR: could not clone {REPO_URL} ({e}).", file=sys.stderr)
            print("If you're offline or the repo is unreachable, download the "
                  "'color' folder manually from the PlantVillage-Dataset repo "
                  "and place the 5 Tomato___* class folders under "
                  f"'{out_dir}'.", file=sys.stderr)
            sys.exit(1)
    else:
        print(f"Found existing clone at {clone_dir}, skipping git clone.")

    src_root = clone_dir / SUBDIR_IN_REPO
    if not src_root.exists():
        print(f"ERROR: expected folder {src_root} not found in the cloned repo. "
              "The upstream repo layout may have changed — inspect it manually.",
              file=sys.stderr)
        sys.exit(1)

    n_copied = 0
    for class_name in TARGET_CLASSES:
        src_class_dir = src_root / class_name
        if not src_class_dir.exists():
            print(f"  [!] class folder not found, skipping: {src_class_dir}")
            continue
        dst_class_dir = out_dir / class_name
        dst_class_dir.mkdir(parents=True, exist_ok=True)
        images = list(src_class_dir.glob("*.*"))
        for img_path in images:
            shutil.copy2(img_path, dst_class_dir / img_path.name)
        n_copied += len(images)
        print(f"  [ok] {class_name}: {len(images)} images -> {dst_class_dir}")

    print(f"\nDone. Copied {n_copied} images across {len(TARGET_CLASSES)} classes into '{out_dir}'.")

    if not args.keep_clone:
        print(f"Removing scratch clone at {clone_dir} ...")
        shutil.rmtree(clone_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
