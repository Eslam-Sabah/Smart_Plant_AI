"""
Summarise the hyperparameter grid search that compare_models.py already ran.

Reads  reports/model_comparison.csv  (rows with stage == "tune_search")
Writes reports/tuning_results.csv and reports/tuning_results.png
No training, no test data: it only reads saved validation results.

Usage:
    python tuning_report.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

CSV = os.path.join("reports", "model_comparison.csv")
OUT_CSV = os.path.join("reports", "tuning_results.csv")
OUT_PNG = os.path.join("reports", "tuning_results.png")

df = pd.read_csv(CSV)
search = df[df["stage"] == "tune_search"].copy()
if search.empty:
    raise SystemExit("No tune_search rows found in model_comparison.csv")

default_cfg = {r.model: json.loads(r.hparams) for r in df[df["stage"] == "default"].itertuples()}


def fmt(cfg):
    return ", ".join(f"{k}={v}" for k, v in cfg.items())


search["cfg"] = search["hparams"].apply(json.loads)
search["is_default"] = [c == default_cfg.get(m) for c, m in zip(search["cfg"], search["model"])]
search["config"] = search["cfg"].apply(fmt)
search = search.sort_values(["model", "val_acc", "val_f1_macro"], ascending=[True, False, False])

table = search[["model", "config", "is_default", "val_acc", "val_f1_macro", "train_seconds"]]
table.to_csv(OUT_CSV, index=False)

models = list(table["model"].unique())
fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 3.8), squeeze=False)
for ax, m in zip(axes[0], models):
    sub = table[table["model"] == m].iloc[::-1]
    colors = ["#2e7d32" if d else "#90a4ae" for d in sub["is_default"]]
    ax.barh(sub["config"], sub["val_acc"], color=colors)
    lo = max(0.0, sub["val_acc"].min() - 0.02)
    ax.set_xlim(lo, min(1.0, sub["val_acc"].max() + 0.01))
    ax.set_title(f"{m} (green = default)", fontsize=10)
    ax.set_xlabel("Validation accuracy (train subset, short run)")
    ax.tick_params(axis="y", labelsize=7)
fig.tight_layout()
fig.savefig(OUT_PNG, dpi=150)
plt.close(fig)

print("===== GRID SEARCH RESULTS (validation) =====")
for m in models:
    sub = table[table["model"] == m].reset_index(drop=True)
    print(f"\n{m}")
    print(sub.drop(columns=["model"]).to_string(index=False))
    best = sub.iloc[0]
    d = sub[sub["is_default"]]
    rank = int(d.index[0]) + 1 if len(d) else None
    gap = float(best["val_acc"] - d.iloc[0]["val_acc"]) if len(d) else None
    spread = float(sub["val_acc"].max() - sub["val_acc"].min())
    print(f"  best: {best['config']} | default rank: {rank}/{len(sub)} | "
          f"best minus default: {gap:.4f} | spread (max-min): {spread:.4f}")

print("\nRule of thumb: with ~5.4k validation images the standard error of accuracy")
print("is about 0.3 points, so gaps below ~0.005 are within noise.")
print(f"\nSaved {OUT_CSV} and {OUT_PNG}")
