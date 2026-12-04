"""Requirement 05 - compare 3 meaningfully different models.

Models
  1. MobileNetV2     (transfer learning, light, depthwise-separable convs)
  2. EfficientNetB0  (transfer learning, compound-scaled, different family)
  3. SmallCNN        (a small CNN trained from scratch - no pretrained weights)

For every model
  - train a DEFAULT baseline on the full train split
  - tune a small documented grid on a SUBSET of train, validated on val
  - retrain the best config on the full train split (if it differs from default)
  - record val accuracy / macro-F1, train time, params, inference ms/image
The test split is touched ONCE at the very end, only for the selected model.

Usage
    python compare_models.py --smoke          # 1-minute pipeline check
    python compare_models.py                  # full run (slow on CPU)
    python compare_models.py --epochs 3 --tune-frac 0.15
    python compare_models.py --models SmallCNN   # run only some models
"""
import argparse
import itertools
import json
import os
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras import layers, models
from keras.applications import EfficientNetB0, MobileNetV2
from sklearn.metrics import f1_score

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="dataset", help="folder with train/val/test")
ap.add_argument("--epochs", type=int, default=5, help="epochs for full training")
ap.add_argument("--tune-epochs", type=int, default=2, help="epochs per grid config")
ap.add_argument("--tune-frac", type=float, default=0.25,
                help="fraction of train used while searching the grid")
ap.add_argument("--models", nargs="+",
                default=["MobileNetV2", "EfficientNetB0", "SmallCNN"])
ap.add_argument("--smoke", action="store_true", help="tiny run to test the pipeline")
ap.add_argument("--skip-default", action="store_true",
                help="reuse the saved default row; only run the tuning part")
args = ap.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "reports")
MODELS_DIR = os.path.join(BASE, "models")
IMG, BATCH, SEED = (224, 224), 32, 42
os.makedirs(OUT, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)


# ------------------------------------------------------------------ data
def load(split, shuffle):
    path = os.path.join(BASE, args.data, split)
    if not os.path.isdir(path):
        raise SystemExit(f"Folder not found: {path}")
    return tf.keras.utils.image_dataset_from_directory(
        path, image_size=IMG, batch_size=BATCH, shuffle=shuffle, seed=SEED)


train_full = load("train", True)
val = load("val", False)
class_names = train_full.class_names
NC = len(class_names)

epochs, tune_epochs = args.epochs, args.tune_epochs
if args.smoke:
    train_full, val = train_full.take(5), val.take(3)
    epochs, tune_epochs = 1, 1
train_sub = train_full.take(max(1, int(len(train_full) * args.tune_frac)))
train_full = train_full.prefetch(tf.data.AUTOTUNE)
train_sub = train_sub.prefetch(tf.data.AUTOTUNE)
val = val.prefetch(tf.data.AUTOTUNE)
y_val = np.concatenate([y.numpy() for _, y in val])
print(f"Classes: {NC} | train batches: {len(train_full)} "
      f"(tuning subset: {len(train_sub)}) | val batches: {len(val)}")


# ---------------------------------------------------------------- models
def augment():
    return [layers.RandomFlip("horizontal"), layers.RandomRotation(0.1)]


def build_transfer(base_cls, rescale, lr, dropout):
    base = base_cls(input_shape=IMG + (3,), include_top=False, weights="imagenet")
    base.trainable = False
    stack = [layers.Input(shape=IMG + (3,)), *augment()]
    if rescale:  # EfficientNet has its own normalisation, expects 0-255
        stack.append(layers.Rescaling(1.0 / 127.5, offset=-1))
    stack += [base, layers.GlobalAveragePooling2D(), layers.Dropout(dropout),
              layers.Dense(NC, activation="softmax")]
    return compile_model(models.Sequential(stack), lr)


def build_mobilenet(lr, dropout):
    return build_transfer(MobileNetV2, True, lr, dropout)


def build_efficientnet(lr, dropout):
    return build_transfer(EfficientNetB0, False, lr, dropout)


def build_cnn(lr, width, dropout=0.3):
    stack = [layers.Input(shape=IMG + (3,)), *augment(),
             layers.Rescaling(1.0 / 255)]
    for mult in (1, 2, 4, 4):
        stack += [layers.Conv2D(width * mult, 3, padding="same", activation="relu"),
                  layers.BatchNormalization(), layers.MaxPooling2D()]
    stack += [layers.GlobalAveragePooling2D(), layers.Dropout(dropout),
              layers.Dense(NC, activation="softmax")]
    return compile_model(models.Sequential(stack), lr)


def compile_model(m, lr):
    m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


# default config is always one of the grid combinations
# Round 2 grid (transfer models): round 1 searched lr=[1e-3, 3e-4], dropout=[0.3, 0.5]
# and the default (the largest lr / smallest dropout) won, so the grid is moved
# toward higher lr and lower dropout. Round 1 results: reports/*_round1.*
REGISTRY = {
    "MobileNetV2": dict(build=build_mobilenet, default=dict(lr=1e-3, dropout=0.3),
                        grid=dict(lr=[1e-3, 3e-3], dropout=[0.1, 0.3])),
    "EfficientNetB0": dict(build=build_efficientnet, default=dict(lr=1e-3, dropout=0.3),
                           grid=dict(lr=[1e-3, 3e-3], dropout=[0.1, 0.3])),
    "SmallCNN": dict(build=build_cnn, default=dict(lr=1e-3, width=32),
                     grid=dict(lr=[1e-3, 5e-4], width=[32, 48])),
}


def combos(grid):
    keys = list(grid)
    return [dict(zip(keys, v)) for v in itertools.product(*grid.values())]


# ------------------------------------------------------------ train / eval
def fit(model, ds, n_epochs):
    cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
                                           restore_best_weights=True)]
    t0 = time.time()
    h = model.fit(ds, validation_data=val, epochs=n_epochs, callbacks=cb, verbose=2)
    return time.time() - t0, len(h.history["loss"])


def evaluate(model, ds, y):
    t0 = time.time()
    pred = model.predict(ds, verbose=0).argmax(1)
    ms = (time.time() - t0) / len(y) * 1000
    return float((pred == y).mean()), float(f1_score(y, pred, average="macro")), ms


def trainable_count(m):
    return int(sum(np.prod(w.shape) for w in m.trainable_weights))


CSV = os.path.join(OUT, "model_comparison.csv")
rows = []
if os.path.isfile(CSV):  # keep earlier results of models not re-run now
    old = pd.read_csv(CSV)
    drop = old["model"].isin(args.models)
    if args.skip_default:
        drop &= old["stage"] != "default"
    rows = old[~drop].to_dict("records")


def save_rows():
    pd.DataFrame(rows).to_csv(CSV, index=False)


def run_full(name, stage, cfg, note=""):
    tf.keras.backend.clear_session()
    m = REGISTRY[name]["build"](**cfg)
    secs, ep = fit(m, train_full, epochs)
    acc, f1, ms = evaluate(m, val, y_val)
    path = os.path.join(MODELS_DIR, f"{name}_{stage}.keras")
    m.save(path)
    rows.append(dict(model=name, stage=stage, hparams=json.dumps(cfg),
                     total_params=m.count_params(), trainable_params=trainable_count(m),
                     train_seconds=round(secs, 1), epochs_run=ep,
                     val_acc=round(acc, 4), val_f1_macro=round(f1, 4),
                     infer_ms_per_img=round(ms, 2), model_path=path, note=note))
    save_rows()
    print(f"[{name} | {stage}] val_acc={acc:.4f} f1={f1:.4f} time={secs:.0f}s")
    return acc


# -------------------------------------------------------------- main loop
for name in args.models:
    spec = REGISTRY[name]
    if args.skip_default:
        saved = [r for r in rows if r["model"] == name and r["stage"] == "default"]
        if not saved:
            raise SystemExit(f"No saved default row for {name}; "
                             "run once without --skip-default.")
        print(f"\n===== {name}: using saved default "
              f"(val_acc={saved[-1]['val_acc']}) =====")
    else:
        print(f"\n===== {name}: default baseline =====")
        run_full(name, "default", spec["default"])

    print(f"\n===== {name}: grid search on {args.tune_frac:.0%} of train =====")
    best_cfg, best_acc = None, -1.0
    for cfg in combos(spec["grid"]):
        tf.keras.backend.clear_session()
        m = spec["build"](**cfg)
        secs, ep = fit(m, train_sub, tune_epochs)
        acc, f1, ms = evaluate(m, val, y_val)
        rows.append(dict(model=name, stage="tune_search", hparams=json.dumps(cfg),
                         total_params=m.count_params(),
                         trainable_params=trainable_count(m),
                         train_seconds=round(secs, 1), epochs_run=ep,
                         val_acc=round(acc, 4), val_f1_macro=round(f1, 4),
                         infer_ms_per_img=round(ms, 2), model_path="",
                         note="trained on train subset"))
        save_rows()
        print(f"  {cfg} -> val_acc={acc:.4f}")
        if acc > best_acc:
            best_cfg, best_acc = cfg, acc

    if best_cfg == spec["default"]:
        base_row = next(r for r in reversed(rows)
                        if r["model"] == name and r["stage"] == "default")
        rows.append({**base_row, "stage": "tuned",
                     "note": "default config was already best in the grid"})
        save_rows()
        print(f"{name}: default config is already the best -> tuned = default")
    else:
        print(f"{name}: best config {best_cfg}; retraining on full train")
        run_full(name, "tuned", best_cfg, note="best grid config")

# ------------------------------------------------------ selection on VAL
df = pd.DataFrame(rows)
final = df[df["stage"].isin(["default", "tuned"])].copy()
summary = final[["model", "stage", "hparams", "total_params", "trainable_params",
                 "train_seconds", "val_acc", "val_f1_macro", "infer_ms_per_img"]]
print("\n===== Validation comparison =====")
print(summary.to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 4))
piv = final.pivot_table(index="model", columns="stage", values="val_acc")
piv.plot.bar(ax=ax, color=["#a5d6a7", "#2e7d32"][:len(piv.columns)])
ax.set_ylabel("Validation accuracy")
ax.set_ylim(max(0, piv.min().min() - 0.1), 1.0)
ax.set_title("Default vs tuned (validation)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "model_comparison.png"), dpi=150)
plt.close()

best = final.sort_values(["val_acc", "val_f1_macro"], ascending=False).iloc[0]
print(f"\nSelected by validation: {best['model']} ({best['stage']}) "
      f"val_acc={best['val_acc']}")

# ------------------------------------------- test set: used ONCE, at the end
if not os.path.isfile(best["model_path"]):
    raise SystemExit("Selected model file is missing; re-run that model.")
test = load("test", False)
if args.smoke:
    test = test.take(3)
y_test = np.concatenate([y.numpy() for _, y in test])
sel = tf.keras.models.load_model(best["model_path"])
t_acc, t_f1, _ = evaluate(sel, test.prefetch(tf.data.AUTOTUNE), y_test)
pd.DataFrame([dict(model=best["model"], stage=best["stage"],
                   hparams=best["hparams"], val_acc=best["val_acc"],
                   test_acc=round(t_acc, 4), test_f1_macro=round(t_f1, 4))]
             ).to_csv(os.path.join(OUT, "final_test_metrics.csv"), index=False)
shutil.copy(best["model_path"], os.path.join(BASE, "plant_model_best.keras"))
print(f"\nTEST (one time): acc={t_acc:.4f}  macro-F1={t_f1:.4f}")
print("Saved: plant_model_best.keras, reports/model_comparison.csv/.png, "
      "reports/final_test_metrics.csv")