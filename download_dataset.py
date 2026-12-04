"""Prepare the PlantVillage colour images in data/PlantVillage.

Source: https://github.com/spMohanty/PlantVillage-Dataset  (folder raw/color)
Licence: CC0 1.0.   Requires git (only if the data is not already present).

Usage:  python download_dataset.py
"""
import os
import shutil
import stat
import subprocess
import sys

REPO = "https://github.com/spMohanty/PlantVillage-Dataset.git"
TMP = "_pv_tmp"
DST = os.path.join("data", "PlantVillage")
EXPECTED_CLASSES = 38
EXPECTED_IMAGES = 54305
EXT = (".jpg", ".jpeg", ".png")


def count(path):
    classes = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
    images = sum(
        1
        for c in classes
        for f in os.listdir(os.path.join(path, c))
        if f.lower().endswith(EXT)
    )
    return len(classes), images


def report(path):
    n_classes, n_images = count(path)
    print(f"Classes: {n_classes} (expected {EXPECTED_CLASSES})")
    print(f"Images : {n_images} (expected {EXPECTED_IMAGES})")
    if (n_classes, n_images) == (EXPECTED_CLASSES, EXPECTED_IMAGES):
        print("OK: dataset matches the one used in the report.")
        return True
    print("WARNING: counts differ from the dataset used in the report.")
    return False


def _force_remove(func, path, _exc):
    # .git files are read-only on Windows; make them writable and retry.
    os.chmod(path, stat.S_IWRITE)
    func(path)


if os.path.isdir(DST) and os.listdir(DST):
    print(f"'{DST}' already exists, nothing to download. Checking it...")
    sys.exit(0 if report(DST) else 1)

if shutil.which("git") is None:
    sys.exit(
        "git was not found. Install git, or download the repository manually from\n"
        f"{REPO[:-4]}\nand copy its raw/color folder to {DST}"
    )

print("Downloading raw/color only (sparse checkout). This can take several minutes...")
try:
    run = lambda *a: subprocess.run(a, check=True)
    run("git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, TMP)
    run("git", "-C", TMP, "sparse-checkout", "set", "raw/color")
    os.makedirs("data", exist_ok=True)
    shutil.move(os.path.join(TMP, "raw", "color"), DST)
finally:
    shutil.rmtree(TMP, onerror=_force_remove, ignore_errors=False) if os.path.isdir(TMP) else None

sys.exit(0 if report(DST) else 1)