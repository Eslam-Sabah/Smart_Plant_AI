import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

BASE = os.path.dirname(os.path.abspath(__file__))
IMG = (224, 224)
BATCH = 32
OUT = os.path.join(BASE, "reports")
CONF_THRESHOLD = 0.6  # نفس حد "غير مؤكد" في التطبيق
os.makedirs(OUT, exist_ok=True)

# ---------- مسارات محتملة (عدّلها لو عندك مكان مختلف) ----------
TEST_DIR_CANDIDATES = [
    os.path.join(BASE, "dataset", "test"),
    os.path.join(BASE, "data", "test"),
    os.path.join(BASE, "dataset_leaky", "test"),
]
DATA_ROOTS = [
    os.path.join(BASE, "data"),
    os.path.join(BASE, "dataset_leaky"),
    os.path.join(BASE, "dataset"),
    BASE,
]
MANIFEST = os.path.join(OUT, "split_manifest.csv")
MODEL_PATH = os.path.join(BASE, "plant_model_best.keras")

def load_class_names_json():
    """يقرا ترتيب الأصناف من class_names.json (لو موجود)."""
    p = os.path.join(BASE, "class_names.json")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [str(x) for x in data]
    if isinstance(data, dict):
        keys = list(data.keys())
        if all(str(k).isdigit() for k in keys):          # {"0": "name"}
            return [data[k] for k in sorted(keys, key=int)]
        if all(isinstance(v, int) for v in data.values()):  # {"name": 0}
            return [k for k, _ in sorted(data.items(), key=lambda kv: kv[1])]
    return None


def resolve_file(root_list, cls, fname):
    """يلاقي المسار الحقيقي للصورة اللي في الـ manifest."""
    options = [fname]
    for root in root_list:
        options += [os.path.join(root, cls, fname), os.path.join(root, fname)]
    for o in options:
        if os.path.isfile(o):
            return o
    return None


def load_from_directory(test_dir):
    ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, image_size=IMG, batch_size=BATCH, shuffle=False)
    names = ds.class_names
    paths = list(ds.file_paths)
    y = np.concatenate([lab.numpy() for _, lab in ds])
    return ds, names, paths, y


def load_from_manifest():
    if not os.path.isfile(MANIFEST):
        raise SystemExit(
            "مش لاقي فولدر test ولا ملف split_manifest.csv.\n"
            "شغّل prepare_data.py الأول، أو عدّل TEST_DIR_CANDIDATES فوق.")
    man = pd.read_csv(MANIFEST)
    man = man[man["split"] == "test"]
    if man.empty:
        raise SystemExit("الـ manifest مفيهوش صور بـ split = test.")

    names = load_class_names_json() or sorted(man["class"].unique())
    cls_idx = {c: i for i, c in enumerate(names)}

    paths, labels, missing = [], [], 0
    for cls, fname in zip(man["class"], man["file"]):
        if cls not in cls_idx:
            continue
        p = resolve_file(DATA_ROOTS, cls, str(fname))
        if p is None:
            missing += 1
            continue
        paths.append(p)
        labels.append(cls_idx[cls])
    if missing:
        print(f"تحذير: {missing} صورة من الـ manifest مش موجودة على الجهاز.")
    if not paths:
        raise SystemExit("ملقتش ولا صورة من الـ manifest. راجع DATA_ROOTS.")

    def _load(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, IMG)
        img.set_shape((*IMG, 3))
        return img, label

    ds = (tf.data.Dataset.from_tensor_slices((paths, labels))
          .map(_load, num_parallel_calls=tf.data.AUTOTUNE)
          .batch(BATCH).prefetch(tf.data.AUTOTUNE))
    return ds, names, paths, np.array(labels)


# ---------- تحميل الموديل والداتا ----------
model = tf.keras.models.load_model(MODEL_PATH)

test_dir = next((d for d in TEST_DIR_CANDIDATES if os.path.isdir(d)), None)
if test_dir:
    print(f"استخدام فولدر الاختبار: {test_dir}")
    test, class_names, paths, y_true = load_from_directory(test_dir)
else:
    print("مفيش فولدر test، هبني الاختبار من split_manifest.csv")
    test, class_names, paths, y_true = load_from_manifest()

# تأكد إن ترتيب الأصناف يطابق التدريب
saved_names = load_class_names_json()
if saved_names and saved_names != list(class_names):
    print("تحذير: ترتيب الأصناف في الفولدر مختلف عن class_names.json!")
    print("النتايج ممكن تطلع غلط. راجع أسماء الفولدرات.")

probs = model.predict(test, verbose=1)
y_pred = probs.argmax(axis=1)
conf = probs.max(axis=1)
correct = y_true == y_pred

# ---------- 1) المقاييس العامة ----------
acc = accuracy_score(y_true, y_pred)
p_m, r_m, f_m, _ = precision_recall_fscore_support(
    y_true, y_pred, average="macro", zero_division=0)
p_w, r_w, f_w, _ = precision_recall_fscore_support(
    y_true, y_pred, average="weighted", zero_division=0)
summary = pd.DataFrame({
    "metric": ["accuracy", "precision_macro", "recall_macro", "f1_macro",
               "precision_weighted", "recall_weighted", "f1_weighted"],
    "value": [acc, p_m, r_m, f_m, p_w, r_w, f_w],
})
summary.to_csv(f"{OUT}/summary_metrics.csv", index=False)
print(f"\nTEST accuracy: {acc * 100:.2f}%  |  macro F1: {f_m:.4f}")

# ---------- 2) تقرير لكل صنف ----------
labels_all = list(range(len(class_names)))
report = classification_report(y_true, y_pred, labels=labels_all,
                               target_names=class_names,
                               output_dict=True, zero_division=0)
rep_df = pd.DataFrame(report).T
rep_df.to_csv(f"{OUT}/per_class_report.csv")
per_class = rep_df.loc[class_names].sort_values("f1-score")
print("\nأضعف 5 أصناف (حسب F1):")
print(per_class.head(5)[["precision", "recall", "f1-score", "support"]].round(3))

fig, ax = plt.subplots(figsize=(8, 10))
ax.barh(per_class.index, per_class["f1-score"], color="#43a047")
ax.set_xlabel("F1-score")
ax.set_xlim(0, 1.05)
ax.set_title("F1 per class (test set)")
plt.tight_layout()
plt.savefig(f"{OUT}/per_class_f1.png", dpi=150)
plt.close()

# ---------- 3) Confusion matrix ----------
cm = confusion_matrix(y_true, y_pred, labels=labels_all)
pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
    f"{OUT}/confusion_matrix.csv")
cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

fig, ax = plt.subplots(figsize=(14, 12))
im = ax.imshow(cm_norm, cmap="Greens", vmin=0, vmax=1)
ax.set_xticks(range(len(class_names)))
ax.set_yticks(range(len(class_names)))
ax.set_xticklabels(class_names, rotation=90, fontsize=6)
ax.set_yticklabels(class_names, fontsize=6)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title("Normalized confusion matrix (test set)")
fig.colorbar(im, fraction=0.03)
plt.tight_layout()
plt.savefig(f"{OUT}/confusion_matrix.png", dpi=150)
plt.close()

pairs = []
for i in range(len(class_names)):
    for j in range(len(class_names)):
        if i != j and cm[i, j] > 0:
            pairs.append((class_names[i], class_names[j], int(cm[i, j])))
pairs.sort(key=lambda t: -t[2])
pd.DataFrame(pairs, columns=["true", "predicted", "count"]).to_csv(
    f"{OUT}/top_confusions.csv", index=False)
print("\nأكثر 5 تلخبطات:")
for t, p, c in pairs[:5]:
    print(f"  {t}  ->  {p}: {c}")

err = pd.DataFrame({
    "path": paths,
    "true": [class_names[i] for i in y_true],
    "predicted": [class_names[i] for i in y_pred],
    "confidence": conf,
    "correct": correct,
})
wrong = err[~err["correct"]].sort_values("confidence", ascending=False)
wrong.to_csv(f"{OUT}/misclassified.csv", index=False)
print(f"\nعدد الأخطاء: {len(wrong)} من {len(err)}")

n_show = min(12, len(wrong))
if n_show:
    cols = 4
    rows = int(np.ceil(n_show / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (_, r) in zip(axes, wrong.head(n_show).iterrows()):
        ax.imshow(tf.keras.utils.load_img(r["path"], target_size=IMG))
        ax.set_title(f"T: {r['true']}\nP: {r['predicted']} ({r['confidence']:.0%})",
                     fontsize=7)
    fig.suptitle("Most confident misclassifications", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{OUT}/misclassified_examples.png", dpi=150)
    plt.close()

print("\nمتوسط الثقة - توقعات صح: "
      f"{conf[correct].mean():.3f} | توقعات غلط: "
      f"{conf[~correct].mean() if (~correct).any() else float('nan'):.3f}")
keep = conf >= CONF_THRESHOLD
if keep.any():
    print(f"عند حد ثقة {CONF_THRESHOLD}: بيتغطى {keep.mean() * 100:.1f}% من الصور "
          f"وبدقة {correct[keep].mean() * 100:.2f}%")

bins = np.linspace(0, 1, 11)
idx = np.digitize(conf, bins[1:-1])
rel = []
for b in range(10):
    m = idx == b
    if m.any():
        rel.append((bins[b] + 0.05, conf[m].mean(), correct[m].mean(), int(m.sum())))
rel_df = pd.DataFrame(rel, columns=["bin_center", "mean_confidence",
                                    "accuracy", "count"])
rel_df.to_csv(f"{OUT}/reliability.csv", index=False)

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
ax.plot(rel_df["mean_confidence"], rel_df["accuracy"], "o-", color="#2e7d32",
        label="model")
ax.set_xlabel("Mean confidence (softmax)")
ax.set_ylabel("Accuracy")
ax.set_title("Reliability diagram")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/reliability_diagram.png", dpi=150)
plt.close()

print(f"\nتم. كل النتايج اتحفظت في فولدر {OUT}/")