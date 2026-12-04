"""Leakage-free split for PlantVillage.

Near-duplicate images (same photo re-saved, flipped, rotated, lightly edited) are
grouped with a perceptual hash, and every group goes entirely to ONE split
(train / val / test). So the test set never contains a sibling of a training image.

Usage:
    python prepare_data_grouped.py
    python prepare_data_grouped.py --thr 12      # stricter grouping (more merges)
"""
import argparse
import csv
import os
import random
import shutil
import sys
from collections import defaultdict

import numpy as np
from PIL import Image

EXT = (".jpg", ".jpeg", ".png")
SIDE = 16  # 16x16 thumbnail -> 256-bit average hash


def thumb_bits(path):
    """256-bit average hash of the image, as a (16, 16) bool array."""
    with Image.open(path) as im:
        im.draft("L", (SIDE * 4, SIDE * 4))  # fast JPEG decode at low res
        im = im.convert("L").resize((SIDE, SIDE), Image.Resampling.BOX)
        a = np.asarray(im, dtype=np.float32)
    return a > a.mean()


def orientations(bits):
    """All 8 flips/rotations of every hash. Average-hash is exactly equivariant,
    so this catches flipped / rotated copies without re-reading any image."""
    for k in range(4):
        r = np.rot90(bits, k, axes=(1, 2))
        yield r
        yield r[:, :, ::-1]


def group_images(bits, thr, block=1024):
    """Union-find over all pairs closer than `thr` bits (in any of 8 orientations)."""
    n = len(bits)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    flat = bits.reshape(n, -1).astype(np.float32)
    sa = flat.sum(1)
    cols = np.arange(n)
    for t in orientations(bits):
        tf = np.ascontiguousarray(t).reshape(n, -1).astype(np.float32)
        st = tf.sum(1)
        for s in range(0, n, block):
            e = min(s + block, n)
            d = sa[s:e, None] + st[None, :] - 2.0 * (flat[s:e] @ tf.T)
            mask = (d <= thr + 0.5) & (cols[None, :] > np.arange(s, e)[:, None])
            for i, j in zip(*np.nonzero(mask)):
                a, b = find(s + int(i)), find(int(j))
                if a != b:
                    parent[a] = b
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return list(groups.values())


def assign_groups(groups, ratios, rng):
    """Greedy: biggest groups first, each to the split furthest below its target."""
    total = sum(len(g) for g in groups)
    target = [r * total for r in ratios]
    count = [0, 0, 0]
    order = list(range(len(groups)))
    rng.shuffle(order)
    order.sort(key=lambda i: -len(groups[i]))
    out = {}
    for gi in order:
        s = max(range(3), key=lambda k: (target[k] - count[k]) / target[k])
        out[gi] = s
        count[s] += len(groups[gi])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/PlantVillage")
    ap.add_argument("--dst", default="dataset")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--thr", type=int, default=8,
                    help="max differing bits (of 256) to call two images duplicates")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if os.path.isdir(args.dst) and os.listdir(args.dst):
        sys.exit(f"'{args.dst}' already exists and is not empty. Rename it first, e.g.\n"
                 f"  Rename-Item {args.dst} {args.dst}_leaky")

    rng = random.Random(args.seed)
    ratios = (0.8, 0.1, 0.1)
    names = ("train", "val", "test")
    os.makedirs(args.reports, exist_ok=True)

    stats, dup_rows, manifest, corrupt = [], [], [], []
    for cls in sorted(os.listdir(args.src)):
        cdir = os.path.join(args.src, cls)
        if not os.path.isdir(cdir):
            continue
        files = sorted(f for f in os.listdir(cdir) if f.lower().endswith(EXT))
        good, bits = [], []
        for f in files:
            try:
                bits.append(thumb_bits(os.path.join(cdir, f)))
                good.append(f)
            except Exception as e:  # corrupt / unreadable image
                corrupt.append((cls, f, type(e).__name__))
        if not good:
            continue
        bits = np.stack(bits)
        groups = group_images(bits, args.thr)
        assign = assign_groups(groups, ratios, rng)

        sizes = [len(g) for g in groups]
        stats.append({
            "class": cls, "images": len(good), "groups": len(groups),
            "images_in_dup_groups": sum(s for s in sizes if s > 1),
            "largest_group": max(sizes),
        })
        for gi, g in enumerate(groups):
            split = names[assign[gi]]
            for i in g:
                manifest.append((cls, good[i], split, f"{cls}#{gi}"))
                if len(g) > 1:
                    dup_rows.append((cls, f"{cls}#{gi}", good[i]))
                out = os.path.join(args.dst, split, cls)
                os.makedirs(out, exist_ok=True)
                shutil.copy(os.path.join(cdir, good[i]), os.path.join(out, good[i]))
        print(f"{cls}: {len(good)} images -> {len(groups)} groups "
              f"(largest {max(sizes)})")

    def write(name, header, rows):
        with open(os.path.join(args.reports, name), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)

    write("dedup_report.csv", list(stats[0].keys()), [list(s.values()) for s in stats])
    write("dup_groups.csv", ["class", "group_id", "file"], dup_rows)
    write("split_manifest.csv", ["class", "file", "split", "group_id"], manifest)
    write("corrupt_files.csv", ["class", "file", "error"], corrupt)

    total = sum(s["images"] for s in stats)
    in_dup = sum(s["images_in_dup_groups"] for s in stats)
    per_split = {n: sum(1 for m in manifest if m[2] == n) for n in names}
    print("\n==== Summary ====")
    print(f"Readable images : {total}   (corrupt skipped: {len(corrupt)})")
    print(f"Images inside near-duplicate groups: {in_dup} ({in_dup / total:.1%})")
    print("Split sizes     :", per_split)
    print(f"Reports saved in '{args.reports}/' (see dup_groups.csv to eyeball groups)")


if __name__ == "__main__":
    main() 