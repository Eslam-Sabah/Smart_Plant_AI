# Smart Plant AI

Plant-leaf disease classification from a single photo: 38 classes (14 crops, healthy or diseased), an explainable model (Grad-CAM) and a Streamlit app with Arabic guidance.

**Intended users:** growers, agriculture students and extension workers who want a quick first indication of a leaf problem. The app is an aid, **not a replacement for an agronomist**.

## Dataset

- **Name:** PlantVillage (Hughes & Salathé, 2015, *An open access repository of images on plant health to enable the development of mobile disease diagnostics*, arXiv:1511.08060).
- **Content:** 54,305 images, 38 classes, 14 crop species; 256x256 RGB JPEG; leaves photographed on uniform backgrounds under laboratory conditions.
- **Source used for this project:** the GitHub repository https://github.com/spMohanty/PlantVillage-Dataset (colour images), stored in `data/PlantVillage` (one sub-folder per class). Original paper: https://arxiv.org/abs/1511.08060
- **License:** CC0 1.0 (public domain dedication), https://creativecommons.org/publicdomain/zero/1.0/
- **Citation:** Hughes, D. P. & Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics through machine learning and crowdsourcing. arXiv:1511.08060.
- **Limitations:** the classes are strongly imbalanced (36x between the largest and smallest class), about 4% of the images are near-duplicates of others, and the lab backgrounds carry some class information (see `reports/eda/eda_findings.txt`). Performance on field photos with cluttered backgrounds is expected to be lower.

## Project structure

```
download_dataset.py   download the raw data into data/PlantVillage
prepare_data.py       leakage-aware split (perceptual-hash groups) -> dataset/{train,val,test}
eda.py                EDA, cleaning evidence, leakage check -> reports/eda/
compare_models.py     3 models: default vs tuned, validation selection, one-time test -> plant_model_best.keras
tuning_report.py      summary of the hyperparameter grid search
error_analysis.py     confusion matrix, per-class metrics, ROC-AUC, calibration -> reports/eval/
evaluate_model.py     evaluation of the saved model
gradcam_xai.py        Grad-CAM, local and global -> reports/xai/
app.py, app_helpers.py  Streamlit application and its input validation / Grad-CAM
class_names.json      class order used by the model
knowledge.json        crop and disease guidance shown in the app
requirements.txt      pinned dependencies
```

## Setup

Python 3.13 (tested with 3.13.7).

```
python -m venv .venv
.venv\Scripts\activate            # Windows PowerShell
pip install -r requirements.txt
```

## Get the data

Place the PlantVillage colour images in `data/PlantVillage/<class_name>/*.jpg`
(38 class folders, 54,305 images in total).

```
python download_dataset.py
```

If the script cannot run (for example `git` is not installed), download the repository
from the GitHub link above manually and copy its colour-image folder to `data/PlantVillage`.

## Reproduce the results

Run from the project folder, in this order:

```
python prepare_data.py            # creates dataset/ and the reports in reports/
python eda.py
python compare_models.py --smoke  # 1-minute pipeline check
python compare_models.py          # full run (slow on CPU); writes plant_model_best.keras
python error_analysis.py --data dataset/test --model plant_model_best.keras --img-size 224
python gradcam_xai.py --data dataset/test --model plant_model_best.keras --img-size 224
python tuning_report.py
```

Notes:
- `prepare_data.py` stops if `dataset/` already exists and is not empty (rename it first).
- `class_names.json` is included. To regenerate it without training:
  `python -c "import os,json; json.dump(sorted(os.listdir('dataset/train')), open('class_names.json','w'), indent=2)"`
- The test split is used once, for the selected model only. `error_analysis.py` and `gradcam_xai.py` read it for reporting after the model has been chosen on the validation split.
- Final numbers are written to `reports/final_test_metrics.csv`, `reports/model_comparison.csv` and `reports/summary_metrics.csv`.
- `dataset_leaky/` is the earlier random (image-level) split kept only as evidence of the leakage problem; it is not used by any final result.

## Method summary

- **Split:** images are grouped by perceptual hash (including flipped and rotated copies) and every group goes to exactly one of train / validation / test (80 / 10 / 10), so near-copies of a training image never appear in the test set.
- **Models:** EfficientNetB0 and MobileNetV2 (transfer learning, frozen ImageNet backbone) and a small CNN trained from scratch.
- **Training protocol:** default baseline first, then a small documented grid (learning rate, dropout or width) on a subset of the training split, scored on validation; the best configuration is retrained on the full training split. The final model is chosen on validation only. Grid results: `reports/model_comparison.csv`, `reports/tuning_results.csv`.
- **Evaluation:** accuracy, macro-F1, per-class precision and recall, one-vs-rest ROC-AUC, confusion matrix, most-confused pairs, most confident mistakes, reliability diagram and ECE.
- **Explainability:** Grad-CAM on the last convolutional map (pre-softmax logit of the predicted class), shown for correct predictions, mistakes and per-class averages. Grad-CAM shows where the model looked, not why it decided.

## Run the app

```
streamlit run app.py
```

Required next to `app.py`: `plant_model_best.keras`, `class_names.json`, `knowledge.json`, `app_helpers.py`.

What the app does with an uploaded photo:
- accepts JPG / PNG up to 10 MB and at least 64 px per side; shows a clear message for empty, corrupt, tiny or huge files instead of crashing;
- warns when the photo does not contain enough plant-coloured pixels (a rough colour heuristic, which can be wrong);
- shows the top predictions as **confidence scores**, not calibrated probabilities (the model is not perfectly calibrated), and flags low-confidence results;
- shows a Grad-CAM heatmap of the predicted class;
- checks at start-up that the model's input size and number of classes match `class_names.json`.

## Limitations

- Trained on laboratory photos; expect lower accuracy on field images, other crops or unseen diseases.
- Visually similar diseases are confused (for example Tomato Early blight, Late blight and Target Spot).
- The "not a leaf" warning is a colour heuristic, not an out-of-distribution detector.
- Hyperparameter search was small (4 configurations per model, one epoch on a training subset); the default configuration won in every case, so a wider search could improve results.
- Treatment advice is general guidance; confirm with an agricultural specialist before using any pesticide.