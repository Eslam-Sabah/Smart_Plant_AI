"""
Section 06: Evaluation, Error Analysis & Reliability for the final selected model.

Outputs (in reports/eval/):
  - confusion_matrix.png / confusion_matrix.csv
  - per_class_metrics.csv
  - top_confused_pairs.csv
  - roc_auc.csv
  - misclassified_examples.png
  - reliability_diagram.png  (+ ECE in summary)
  - confidence_hist.png
  - summary.json

NOTE: this uses the TEST split. Run it ONCE on the final selected model,
for reporting only. Do not use these numbers to choose between models.

Usage:
    python error_analysis.py --data dataset/test --model plant_model_best.keras --img-size 224
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="dataset/test", help="test folder (one subfolder per class)")
    p.add_argument("--model", default="plant_model_best.keras")
    p.add_argument("--class-names", default="class_names.json")
    p.add_argument("--img-size", type=int, default=224, help="MUST match training")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--out", default="reports/eval")
    p.add_argument("--n-bins", type=int, default=15)
    p.add_argument("--n-errors", type=int, default=24)
    return p.parse_args()


def load_class_names(path):
    """Return a list of class names from class_names.json, or None."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        # either {"0": "name"} or {"name": 0}
        first_val = next(iter(data.values()))
        if isinstance(first_val, str):
            return [data[k] for k in sorted(data, key=lambda x: int(x))]
        return [k for k, _ in sorted(data.items(), key=lambda kv: kv[1])]
    return None


def expected_calibration_error(conf, correct, n_bins=15):
    bins = np.linspace(0, 1, n_bins + 1)
    ece, rows = 0.0, []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        acc, avg_conf = correct[m].mean(), conf[m].mean()
        ece += (m.sum() / len(conf)) * abs(acc - avg_conf)
        rows.append((avg_conf, acc, int(m.sum())))
    return ece, rows


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)

    names = load_class_names(a.class_names)
    ds = tf.keras.utils.image_dataset_from_directory(
        a.data,
        image_size=(a.img_size, a.img_size),
        batch_size=a.batch,
        shuffle=False,  # IMPORTANT: keeps predictions aligned with file paths
        label_mode="int",
        class_names=names,
    )
    class_names = ds.class_names
    n_classes = len(class_names)
    file_paths = np.array(ds.file_paths)
    print(f"Found {len(file_paths)} images, {n_classes} classes")

    model = tf.keras.models.load_model(a.model)
    probs = model.predict(ds, verbose=1)
    # If the model outputs logits, convert to probabilities
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-3):
        probs = tf.nn.softmax(probs, axis=1).numpy()

    y_true = np.concatenate([y.numpy() for _, y in ds])
    y_pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = (y_pred == y_true).astype(float)

    # ---------- Overall metrics ----------
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro")
    f1_weighted = f1_score(y_true, y_pred, average="weighted")
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))
    try:
        auc_macro = roc_auc_score(y_bin, probs, average="macro")
        per_class_auc = roc_auc_score(y_bin, probs, average=None)
        pd.DataFrame({"class": class_names, "roc_auc_ovr": per_class_auc}).to_csv(
            os.path.join(a.out, "roc_auc.csv"), index=False
        )
    except ValueError as e:
        auc_macro = None
        print("ROC-AUC skipped:", e)

    # ---------- Per-class metrics ----------
    rep = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    rep_df = pd.DataFrame(rep).T
    rep_df.to_csv(os.path.join(a.out, "per_class_metrics.csv"))
    worst = (
        rep_df.loc[class_names].sort_values("f1-score").head(5)[["precision", "recall", "f1-score", "support"]]
    )

    # ---------- Confusion matrix ----------
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
        os.path.join(a.out, "confusion_matrix.csv")
    )
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(18, 16))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Normalized confusion matrix (test)")
    fig.colorbar(im, fraction=0.03)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # ---------- Top confused pairs ----------
    pairs = []
    for i in range(n_classes):
        for j in range(n_classes):
            if i != j and cm[i, j] > 0:
                pairs.append((class_names[i], class_names[j], int(cm[i, j])))
    pairs_df = pd.DataFrame(pairs, columns=["true", "predicted", "count"]).sort_values(
        "count", ascending=False
    )
    pairs_df.to_csv(os.path.join(a.out, "top_confused_pairs.csv"), index=False)

    # ---------- Misclassified examples (most confident mistakes first) ----------
    wrong_idx = np.where(y_pred != y_true)[0]
    wrong_idx = wrong_idx[np.argsort(-conf[wrong_idx])][: a.n_errors]
    if len(wrong_idx):
        cols = 6
        rows = int(np.ceil(len(wrong_idx) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.4))
        axes = np.atleast_1d(axes).ravel()
        for ax in axes:
            ax.axis("off")
        for ax, i in zip(axes, wrong_idx):
            ax.imshow(Image.open(file_paths[i]).convert("RGB"))
            ax.set_title(
                f"T: {class_names[y_true[i]]}\nP: {class_names[y_pred[i]]} ({conf[i]:.2f})",
                fontsize=6,
            )
        fig.suptitle("Most confident misclassifications", fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "misclassified_examples.png"), dpi=130)
        plt.close(fig)
        pd.DataFrame(
            {
                "file": file_paths[wrong_idx],
                "true": [class_names[k] for k in y_true[wrong_idx]],
                "predicted": [class_names[k] for k in y_pred[wrong_idx]],
                "confidence": conf[wrong_idx],
            }
        ).to_csv(os.path.join(a.out, "misclassified_examples.csv"), index=False)

    # ---------- Reliability / calibration ----------
    ece, rows_ = expected_calibration_error(conf, correct, a.n_bins)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    if rows_:
        xs, ys, _ = zip(*rows_)
        ax.plot(xs, ys, "o-", label=f"Model (ECE={ece:.4f})")
    ax.set_xlabel("Mean confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title("Reliability diagram")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "reliability_diagram.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(conf[correct == 1], bins=30, alpha=0.7, label="Correct")
    if (correct == 0).any():
        ax.hist(conf[correct == 0], bins=30, alpha=0.7, label="Wrong")
    ax.set_yscale("log")
    ax.set_xlabel("Max softmax score")
    ax.set_ylabel("Count (log)")
    ax.set_title("Confidence: correct vs wrong")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "confidence_hist.png"), dpi=150)
    plt.close(fig)

    # ---------- Summary ----------
    summary = {
        "n_images": int(len(y_true)),
        "accuracy": float(acc),
        "macro_f1": float(f1_macro),
        "weighted_f1": float(f1_weighted),
        "roc_auc_macro_ovr": None if auc_macro is None else float(auc_macro),
        "ece": float(ece),
        "n_errors": int((y_pred != y_true).sum()),
        "mean_conf_correct": float(conf[correct == 1].mean()),
        "mean_conf_wrong": float(conf[correct == 0].mean()) if (correct == 0).any() else None,
    }
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n===== SUMMARY =====")
    print(json.dumps(summary, indent=2))
    print("\n5 weakest classes (by F1):")
    print(worst.to_string())
    print("\nTop 10 confused pairs:")
    print(pairs_df.head(10).to_string(index=False))
    print(f"\nSaved everything to {a.out}/")


if __name__ == "__main__":
    main()
