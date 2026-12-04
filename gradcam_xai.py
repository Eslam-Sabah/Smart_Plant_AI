"""
Section 07: Explainable AI with Grad-CAM for the final selected model.

LOCAL  (why did the model produce THIS output?)
  - gradcam_correct.png       random correct predictions (one per class)
  - gradcam_errors.png        the most confident mistakes
  - gradcam_focus_errors.png  mistakes for one class of interest (default: Tomato Early blight)

GLOBAL (what does the model look at overall?)
  - gradcam_class_means.png   mean heatmap per class
  - border_attention.csv      share of heatmap energy near the image border, per class
                              (proxy for background reliance; compared to a uniform baseline)

Heatmaps are computed for the PREDICTED class, from the last convolutional feature map.
Grad-CAM is coarse (e.g. 7x7 upsampled) and shows where the model looked, not proof of causation.

Usage:
    python gradcam_xai.py --data dataset/test --model plant_model_best.keras --img-size 224
"""
import argparse
import json
import os
import textwrap

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="dataset/test")
    p.add_argument("--model", default="plant_model_best.keras")
    p.add_argument("--class-names", default="class_names.json")
    p.add_argument("--img-size", type=int, default=224, help="MUST match training")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--out", default="reports/xai")
    p.add_argument("--focus", default="Tomato___Early_blight", help="class to study errors for")
    p.add_argument("--n-show", type=int, default=8)
    p.add_argument("--per-class", type=int, default=10, help="images per class for the global analysis")
    p.add_argument("--margin", type=float, default=0.2, help="border width as a fraction of image side")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_class_names(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        first_val = next(iter(data.values()))
        if isinstance(first_val, str):
            return [data[k] for k in sorted(data, key=lambda x: int(x))]
        return [k for k, _ in sorted(data.items(), key=lambda kv: kv[1])]
    return None


def build_cam_fn(model):
    """
    Split the model into: pre layers -> feature extractor (exposes last conv map)
    -> post layers -> final Dense. Gradients are taken on the pre-softmax logits.
    """
    last = model.layers[-1]
    if not isinstance(last, tf.keras.layers.Dense):
        raise RuntimeError("Last layer is not Dense; this script expects a softmax Dense head.")

    nested = [l for l in model.layers if isinstance(l, tf.keras.Model)]
    if nested:
        base = max(nested, key=lambda l: len(l.layers))  # the backbone, not the augmentation block
        idx = model.layers.index(base)
        pre = [l for l in model.layers[:idx] if not isinstance(l, tf.keras.layers.InputLayer)]
        post = model.layers[idx + 1 : -1]
        conv = next(l for l in reversed(base.layers) if len(l.output.shape) == 4)
        sub = tf.keras.Model(base.inputs, [conv.output, base.output])
        print(f"Backbone: {base.name} | CAM layer: {conv.name}")
    else:
        pre, post = [], []
        conv = next(l for l in reversed(model.layers[:-1]) if len(l.output.shape) == 4)
        sub = tf.keras.Model(model.inputs, [conv.output, last.input])
        print(f"Flat model | CAM layer: {conv.name}")

    def cam_batch(x, class_idx=None):
        x = tf.convert_to_tensor(x, dtype=tf.float32)
        for l in pre:
            x = l(x, training=False)
        with tf.GradientTape() as tape:
            conv_out, y = sub(x, training=False)
            tape.watch(conv_out)
            for l in post:
                y = l(y, training=False)
            logits = tf.matmul(y, last.kernel) + last.bias
            probs = tf.nn.softmax(logits, axis=1)
            cls = tf.argmax(logits, axis=1) if class_idx is None else tf.constant(class_idx, dtype=tf.int64)
            score = tf.reduce_sum(tf.gather(logits, cls, axis=1, batch_dims=1))
        grads = tape.gradient(score, conv_out)
        w = tf.reduce_mean(grads, axis=(1, 2))
        cam = tf.nn.relu(tf.reduce_sum(conv_out * w[:, None, None, :], axis=-1))
        cam = cam / (tf.reduce_max(cam, axis=(1, 2), keepdims=True) + 1e-8)
        return cam.numpy(), probs.numpy()

    return cam_batch


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = a.img_size
    rng = np.random.default_rng(a.seed)

    names = load_class_names(a.class_names)
    ds = tf.keras.utils.image_dataset_from_directory(
        a.data, image_size=(S, S), batch_size=32, shuffle=False, label_mode="int", class_names=names
    )
    class_names = ds.class_names
    n_classes = len(class_names)
    files = np.array(ds.file_paths)
    y_true = np.concatenate([y.numpy() for _, y in ds])

    model = tf.keras.models.load_model(a.model)
    cam_batch = build_cam_fn(model)

    probs_all = model.predict(ds, verbose=1)
    y_pred = probs_all.argmax(1)
    conf = probs_all.max(1)
    print(f"Test accuracy (sanity check): {(y_pred == y_true).mean():.4f}")

    def load_img(path):
        img = tf.io.read_file(path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        return tf.image.resize(img, (S, S)).numpy()

    def explain(paths):
        """Return uint8 images, upsampled CAMs (N,S,S) for the predicted class, and probs."""
        imgs, cams, probs = [], [], []
        for s in range(0, len(paths), a.batch):
            x = np.stack([load_img(p) for p in paths[s : s + a.batch]])
            c, p = cam_batch(x)
            c = tf.image.resize(c[..., None], (S, S), method="bilinear").numpy()[..., 0]
            c = c / (c.max(axis=(1, 2), keepdims=True) + 1e-8)
            imgs.append(np.clip(x, 0, 255).astype(np.uint8))
            cams.append(c)
            probs.append(p)
        return np.concatenate(imgs), np.concatenate(cams), np.concatenate(probs)

    def plot_grid(idx, title, fname):
        if len(idx) == 0:
            print(f"Skipped {fname}: no examples")
            return
        imgs, cams, _ = explain(list(files[idx]))
        n = len(idx)
        fig, axes = plt.subplots(2, n, figsize=(2.4 * n, 5.6), squeeze=False)
        for k, i in enumerate(idx):
            t = textwrap.fill(class_names[y_true[i]], 18)
            p = textwrap.fill(class_names[y_pred[i]], 18)
            axes[0, k].imshow(imgs[k])
            axes[0, k].set_title(f"T: {t}\nP: {p}\nconf {conf[i]:.2f}", fontsize=6)
            axes[1, k].imshow(imgs[k])
            axes[1, k].imshow(cams[k], cmap="jet", alpha=0.45)
            for r in (0, 1):
                axes[r, k].axis("off")
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, fname), dpi=140)
        plt.close(fig)

    wrong = np.where(y_pred != y_true)[0]
    right = np.where(y_pred == y_true)[0]

    # ---------- LOCAL ----------
    cls_order = rng.permutation(n_classes)
    picked = []
    for c in cls_order:
        cand = right[y_true[right] == c]
        if len(cand):
            picked.append(int(rng.choice(cand)))
        if len(picked) == a.n_show:
            break
    plot_grid(np.array(picked, dtype=int), "Grad-CAM: correct predictions (top: image, bottom: heatmap for predicted class)", "gradcam_correct.png")

    top_err = wrong[np.argsort(-conf[wrong])][: a.n_show]
    plot_grid(top_err, "Grad-CAM: most confident mistakes", "gradcam_errors.png")

    if a.focus in class_names:
        f_id = class_names.index(a.focus)
        f_err = wrong[y_true[wrong] == f_id]
        f_err = f_err[np.argsort(-conf[f_err])][: a.n_show]
        plot_grid(f_err, f"Grad-CAM: mistakes where the true class is {a.focus}", "gradcam_focus_errors.png")
    else:
        print(f"Focus class '{a.focus}' not found; skipped focus figure.")

    # ---------- GLOBAL ----------
    sel = []
    for c in range(n_classes):
        idx_c = np.where(y_true == c)[0]
        take = rng.choice(idx_c, size=min(a.per_class, len(idx_c)), replace=False)
        sel.extend(int(i) for i in take)
    sel = np.array(sel)

    m = int(S * a.margin)
    baseline = 1.0 - ((S - 2 * m) ** 2) / (S * S)
    sums = np.zeros((n_classes, S, S), dtype=np.float64)
    counts = np.zeros(n_classes)
    border = [[] for _ in range(n_classes)]

    chunk = 64
    for s in range(0, len(sel), chunk):
        part = sel[s : s + chunk]
        _, cams, _ = explain(list(files[part]))
        for k, i in enumerate(part):
            c = y_true[i]
            sums[c] += cams[k]
            counts[c] += 1
            tot = cams[k].sum() + 1e-8
            border[c].append(1.0 - cams[k][m : S - m, m : S - m].sum() / tot)
        print(f"Global analysis: {min(s + chunk, len(sel))}/{len(sel)}")

    cols = 7
    rows = int(np.ceil(n_classes / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.4))
    for ax in axes.ravel():
        ax.axis("off")
    for c in range(n_classes):
        mean_cam = sums[c] / max(counts[c], 1)
        mean_cam = mean_cam / (mean_cam.max() + 1e-8)
        ax = axes.ravel()[c]
        ax.imshow(mean_cam, cmap="jet", vmin=0, vmax=1)
        ax.set_title(textwrap.fill(class_names[c], 20), fontsize=5)
    fig.suptitle("Mean Grad-CAM heatmap per class (predicted class, test images)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "gradcam_class_means.png"), dpi=140)
    plt.close(fig)

    df = pd.DataFrame(
        {
            "class": class_names,
            "n_images": counts.astype(int),
            "border_attention": [float(np.mean(b)) if b else np.nan for b in border],
        }
    ).sort_values("border_attention", ascending=False)
    df.to_csv(os.path.join(a.out, "border_attention.csv"), index=False)

    print("\n===== GLOBAL SUMMARY =====")
    print(f"Mean border attention : {df['border_attention'].mean():.3f}")
    print(f"Uniform-attention baseline (border area share): {baseline:.3f}")
    print("\nClasses with the HIGHEST border attention (possible background reliance):")
    print(df.head(5).to_string(index=False))
    print("\nClasses with the LOWEST border attention:")
    print(df.tail(5).to_string(index=False))
    print(f"\nSaved everything to {a.out}/")


if __name__ == "__main__":
    main()
