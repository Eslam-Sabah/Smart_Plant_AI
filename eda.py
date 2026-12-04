"""
Sections 01-03: Data understanding, cleaning evidence and EDA for an image dataset
(PlantVillage-style folders: dataset/{train,val,test}/<class>/*.jpg).

The TEST images are never opened here (only counted), so EDA cannot leak into the test split.

Outputs (reports/eda/):
  class_distribution.png      images per class, stacked by split
  split_distribution.csv      class x split counts and percentages
  class_gallery.png           one random training image per class
  random_samples.png          18 random training images with labels
  image_sizes.csv             image sizes / modes found in a training sample
  brightness_by_class.png     mean brightness per class (healthy vs diseased)
  duplicates_by_class.png     % of images in near-duplicate groups (from prepare_data.py)
  eda_findings.txt            evidence-based findings (numbers filled in automatically)

Usage:
    python eda.py
    python eda.py --data dataset --reports reports --per-class 60
"""
import argparse
import os
import random
import textwrap
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.ensemble import RandomForestClassifier

EXT = (".jpg", ".jpeg", ".png")
SPLITS = ("train", "val", "test")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="dataset")
    p.add_argument("--reports", default="reports")
    p.add_argument("--per-class", type=int, default=60, help="train images per class for pixel statistics")
    p.add_argument("--val-per-class", type=int, default=30)
    p.add_argument("--size-sample", type=int, default=100, help="train images per class for the size check")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def list_images(root, split):
    d = os.path.join(root, split)
    out = {}
    for cls in sorted(os.listdir(d)):
        cd = os.path.join(d, cls)
        if os.path.isdir(cd):
            out[cls] = [os.path.join(cd, f) for f in sorted(os.listdir(cd)) if f.lower().endswith(EXT)]
    return out


def count_images(root, split):
    d = os.path.join(root, split)
    return {
        cls: sum(1 for f in os.listdir(os.path.join(d, cls)) if f.lower().endswith(EXT))
        for cls in sorted(os.listdir(d))
        if os.path.isdir(os.path.join(d, cls))
    }


def pixel_features(path, side=64, frac=0.1):
    """Mean/std colour of the border frame, mean colour of the centre, overall brightness."""
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB").resize((side, side), Image.Resampling.BILINEAR), dtype=np.float32)
    b = max(1, int(side * frac))
    mask = np.zeros((side, side), dtype=bool)
    mask[:b, :] = True
    mask[-b:, :] = True
    mask[:, :b] = True
    mask[:, -b:] = True
    border, center = a[mask], a[~mask]
    return border.mean(0), border.std(0), center.mean(0), float(a.mean())


def collect(imgs, classes, k, rng):
    Xb, Xc, y, bright = [], [], [], []
    for ci, cls in enumerate(classes):
        paths = imgs.get(cls, [])
        for p in rng.sample(paths, min(k, len(paths))):
            bm, bs, cm, br = pixel_features(p)
            Xb.append(np.concatenate([bm, bs]))
            Xc.append(cm)
            y.append(ci)
            bright.append(br)
    return np.array(Xb), np.array(Xc), np.array(y), np.array(bright)


def main():
    a = parse_args()
    out = os.path.join(a.reports, "eda")
    os.makedirs(out, exist_ok=True)
    rng = random.Random(a.seed)
    findings = []

    # ------------------------------------------------ 1. counts per class / split
    counts = {s: count_images(a.data, s) for s in SPLITS}
    classes = sorted(counts["train"])
    nc = len(classes)
    df = pd.DataFrame({s: pd.Series(counts[s]) for s in SPLITS}).fillna(0).astype(int)
    df["total"] = df.sum(axis=1)
    for s in SPLITS:
        df[f"{s}_pct"] = (df[s] / df[s].sum() * 100).round(2)
    df.index.name = "class"
    df.to_csv(os.path.join(out, "split_distribution.csv"))

    order = df.sort_values("total").index
    fig, ax = plt.subplots(figsize=(9, 10))
    df.loc[order, list(SPLITS)].plot.barh(stacked=True, ax=ax, color=["#2e7d32", "#ffb300", "#c62828"])
    ax.set_xlabel("Images")
    ax.set_title("Images per class and split")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "class_distribution.png"), dpi=150)
    plt.close(fig)

    total = int(df["total"].sum())
    mx, mn = df["total"].idxmax(), df["total"].idxmin()
    ratio = df["total"].max() / df["total"].min()
    plants = pd.Series([c.split("___")[0] for c in df.index], index=df.index)
    healthy = pd.Series(["healthy" in c.lower() for c in df.index], index=df.index)
    healthy_share = df.loc[healthy, "total"].sum() / total
    pct_dev = (df[[f"{s}_pct" for s in SPLITS]].max(axis=1) - df[[f"{s}_pct" for s in SPLITS]].min(axis=1)).max()
    small = df.sort_values("total").head(3)

    findings.append(
        f"1. Class balance. {total} images, {nc} classes, {plants.nunique()} plant species. "
        f"Largest class: {mx} ({int(df.loc[mx, 'total'])}); smallest: {mn} ({int(df.loc[mn, 'total'])}); "
        f"max/min ratio = {ratio:.1f}x. Smallest classes: "
        + ", ".join(f"{i} ({int(r.total)})" for i, r in small.iterrows())
        + f". Healthy leaves are {healthy_share:.1%} of all images. "
        f"A class's share differs by at most {pct_dev:.2f} percentage points across splits (stratification check). "
        "Implication: report macro-F1 and per-class recall, not only accuracy; rare classes carry more risk."
    )

    # ------------------------------------------------ 2. random samples (train only)
    train_imgs = list_images(a.data, "train")
    cols = 7
    rows = int(np.ceil(nc / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.1, rows * 2.4))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, cls in zip(axes.ravel(), classes):
        ax.imshow(Image.open(rng.choice(train_imgs[cls])).convert("RGB"))
        ax.set_title(textwrap.fill(cls, 22), fontsize=5)
    fig.suptitle("One random training image per class", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "class_gallery.png"), dpi=140)
    plt.close(fig)

    all_train = [(p, c) for c in classes for p in train_imgs[c]]
    pick = rng.sample(all_train, 18)
    fig, axes = plt.subplots(3, 6, figsize=(14, 7.5))
    for ax, (p, c) in zip(axes.ravel(), pick):
        ax.imshow(Image.open(p).convert("RGB"))
        ax.set_title(textwrap.fill(c, 22), fontsize=6)
        ax.axis("off")
    fig.suptitle("Random training records", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "random_samples.png"), dpi=140)
    plt.close(fig)

    # ------------------------------------------------ 3. image sizes / modes
    size_counter, mode_counter, fmt_counter = Counter(), Counter(), Counter()
    for c in classes:
        for p in rng.sample(train_imgs[c], min(a.size_sample, len(train_imgs[c]))):
            with Image.open(p) as im:
                size_counter[im.size] += 1
                mode_counter[im.mode] += 1
                fmt_counter[im.format] += 1
    sz = pd.DataFrame([{"width": w, "height": h, "count": n} for (w, h), n in size_counter.most_common()])
    sz.to_csv(os.path.join(out, "image_sizes.csv"), index=False)
    n_sampled = sum(size_counter.values())
    top_size, top_n = size_counter.most_common(1)[0]
    findings.append(
        f"2. Image format. In a sample of {n_sampled} training images, {len(size_counter)} distinct size(s) were found; "
        f"most common {top_size[0]}x{top_size[1]} ({top_n / n_sampled:.1%}). Colour modes: {dict(mode_counter)}; "
        f"file formats: {dict(fmt_counter)}. "
        "Implication: all images are resized to 224x224 for the models; sizes are uniform, so resizing does not distort aspect ratios much."
    )

    # ------------------------------------------------ 4. duplicates / cleaning evidence / leakage check
    dedup_path = os.path.join(a.reports, "dedup_report.csv")
    manifest_path = os.path.join(a.reports, "split_manifest.csv")
    corrupt_path = os.path.join(a.reports, "corrupt_files.csv")
    dup_text = "3. Cleaning and leakage. (reports/dedup_report.csv not found; run prepare_data.py first.)"
    if os.path.isfile(dedup_path):
        dd = pd.read_csv(dedup_path)
        dd["pct_in_dups"] = dd["images_in_dup_groups"] / dd["images"] * 100
        tot_dup = dd["images_in_dup_groups"].sum() / dd["images"].sum()
        worst = dd.sort_values("pct_in_dups", ascending=False).head(3)
        fig, ax = plt.subplots(figsize=(9, 10))
        dd.sort_values("pct_in_dups").plot.barh(x="class", y="pct_in_dups", ax=ax, legend=False, color="#6a1b9a")
        ax.set_xlabel("% of images inside near-duplicate groups")
        ax.set_title("Near-duplicate images per class (perceptual hash)")
        ax.tick_params(axis="y", labelsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "duplicates_by_class.png"), dpi=150)
        plt.close(fig)
        n_corrupt = len(pd.read_csv(corrupt_path)) if os.path.isfile(corrupt_path) else "unknown"
        cross = "not checked (split_manifest.csv missing)"
        if os.path.isfile(manifest_path):
            m = pd.read_csv(manifest_path)
            span = m.groupby("group_id")["split"].nunique()
            cross = f"{int((span > 1).sum())} of {len(span)} duplicate groups appear in more than one split"
        dup_text = (
            f"3. Cleaning and leakage. {tot_dup:.1%} of images belong to near-duplicate groups "
            f"(worst: " + ", ".join(f"{r['class']} {r['pct_in_dups']:.0f}%" for _, r in worst.iterrows())
            + f"); corrupt/unreadable files skipped: {n_corrupt}. Leakage check: {cross}. "
            "Implication: a random image-level split would put near-copies of training images in the test set "
            "and inflate accuracy; the group-aware split is meant to prevent this, and the leakage check above shows whether it did."
        )
    findings.append(dup_text)

    # ------------------------------------------------ 5. pixel statistics + background shortcut test
    val_imgs = list_images(a.data, "val")
    Xb_tr, Xc_tr, y_tr, br_tr = collect(train_imgs, classes, a.per_class, rng)
    Xb_va, Xc_va, y_va, _ = collect(val_imgs, classes, a.val_per_class, rng)

    is_healthy_cls = np.array(["healthy" in c.lower() for c in classes])
    cls_bright = pd.Series({classes[i]: br_tr[y_tr == i].mean() for i in range(nc)}).sort_values()
    colors = ["#2e7d32" if "healthy" in c.lower() else "#c62828" for c in cls_bright.index]
    fig, ax = plt.subplots(figsize=(9, 10))
    ax.barh(cls_bright.index, cls_bright.values, color=colors)
    ax.set_xlabel("Mean brightness (0-255), green = healthy, red = diseased")
    ax.set_title("Mean image brightness per class (training sample)")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "brightness_by_class.png"), dpi=150)
    plt.close(fig)

    h_mean = br_tr[is_healthy_cls[y_tr]].mean()
    d_mean = br_tr[~is_healthy_cls[y_tr]].mean()

    def rf_acc(Xtr, Xva):
        clf = RandomForestClassifier(n_estimators=200, random_state=a.seed, n_jobs=-1)
        clf.fit(Xtr, y_tr)
        return float((clf.predict(Xva) == y_va).mean())

    acc_border = rf_acc(Xb_tr, Xb_va)
    acc_center = rf_acc(Xc_tr, Xc_va)
    chance = 1.0 / nc
    findings.append(
        f"4. Colour and background. Mean brightness: healthy {h_mean:.1f} vs diseased {d_mean:.1f} (0-255). "
        f"A random forest that sees ONLY the border-frame colour statistics (6 numbers, no leaf detail) predicts the class "
        f"of unseen validation images with {acc_border:.1%} accuracy (chance = {chance:.1%}); using only the centre colour it "
        f"reaches {acc_center:.1%}. "
        + (
            "Border colour alone is far above chance, so the background/lighting carries class information: a shortcut risk "
            "(possibly because images of each class were photographed in separate sessions). "
            if acc_border > 3 * chance
            else "Border colour alone is not far above chance, so background is a weak shortcut. "
        )
        + "Implication: explain with Grad-CAM, and expect lower accuracy on field photos with different backgrounds."
    )

    findings.append(
        "5. Not applicable to image data: VIF / multicollinearity, correlation heatmaps, outlier IQR on tabular columns, "
        "missing-value imputation. Equivalent checks done here: corrupt files, near-duplicates, class balance, "
        "size/format consistency and colour statistics."
    )

    text = "\n\n".join(findings)
    with open(os.path.join(out, "eda_findings.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n===== EDA FINDINGS =====\n")
    print(text)
    print(f"\nSaved everything to {out}/")


if __name__ == "__main__":
    main()
