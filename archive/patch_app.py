"""Applies the app.py fixes automatically (all-or-nothing).

What it changes in app.py:
  1. imports the helpers from app_helpers.py
  2. friendly errors if project files are missing / unreadable + model-vs-app schema check
  3. safe image loading (corrupt, huge, tiny, transparent files) instead of crashing
  4. soft warning when the photo does not look like a plant leaf
  5. labels the confidence as a raw SCORE (not a calibrated probability)
  6. Grad-CAM from app_helpers (training=False + logits), which fixes heatmaps that
     did not match the photo

Usage (from the project folder, with app.py and app_helpers.py next to it):
    python patch_app.py
A backup is saved as app_backup_before_patch.py. If any expected text is not found,
NOTHING is written and the script says which part did not match.
"""
import sys

APP = "app.py"
BACKUP = "app_backup_before_patch.py"

REPLACEMENTS = [
    (
        "from PIL import Image, ImageOps\n",
        "from PIL import Image, ImageOps\n"
        "\n"
        "from app_helpers import check_schema, gradcam_logits, leaf_like_ratio, load_uploaded_image\n",
    ),
    (
        "model = load_model()\n"
        "class_names = get_class_names()\n"
        "kb = load_json(KNOWLEDGE_PATH)\n",
        "_missing = [p.name for p in (MODEL_PATH, CLASS_NAMES_PATH, KNOWLEDGE_PATH) if not p.exists()]\n"
        "if _missing:\n"
        "    st.error(\"ملفات ناقصة جنب app.py: \" + \", \".join(_missing))\n"
        "    st.stop()\n"
        "\n"
        "try:\n"
        "    model = load_model()\n"
        "    class_names = get_class_names()\n"
        "    kb = load_json(KNOWLEDGE_PATH)\n"
        "except Exception as e:\n"
        "    st.error(\"معرفتش أحمّل ملفات المشروع (الموديل أو أسماء الكلاسات أو knowledge.json).\")\n"
        "    st.caption(f\"{type(e).__name__}: {e}\")\n"
        "    st.stop()\n"
        "\n"
        "_problems = check_schema(model, class_names, IMG_SIZE)\n"
        "if _problems:\n"
        "    st.error(\"الموديل وملفات التطبيق مش متوافقين:\")\n"
        "    for _p in _problems:\n"
        "        st.write(\"- \" + _p)\n"
        "    st.stop()\n",
    ),
    (
        "file_bytes = uploaded.getvalue()\n"
        "image = Image.open(io.BytesIO(file_bytes))\n",
        "image, file_bytes, _err = load_uploaded_image(uploaded.getvalue())\n"
        "if _err:\n"
        "    st.error(_err)\n"
        "    st.stop()\n"
        "\n"
        "if leaf_like_ratio(image) < 0.15:\n"
        "    st.warning(\"⚠️ الصورة ما فيهاش مساحة كفاية بألوان نباتية، ممكن تكون مش ورقة نبات. \"\n"
        "               \"النتيجة ممكن تكون غير موثوقة.\")\n",
    ),
    (
        "<span>نسبة الثقة</span>",
        "<span>درجة ثقة الموديل (Score)</span>",
    ),
    (
        "        st.warning(\"ثقة الموديل منخفضة. جرب صورة أوضح لورقة واحدة وإضاءة كويسة.\")\n",
        "        st.warning(\"ثقة الموديل منخفضة. جرب صورة أوضح لورقة واحدة وإضاءة كويسة.\")\n"
        "    st.caption(\"درجة الثقة هنا Score خام من الموديل، مش احتمال مُعايَر. استخدمها كمؤشر مش كنسبة مضمونة.\")\n",
    ),
    (
        "with tab3:\n    rows = \"\"\n",
        "with tab3:\n"
        "    st.caption(\"الأرقام دي درجات (Scores) من الموديل، مش احتمالات مُعايَرة.\")\n"
        "    rows = \"\"\n",
    ),
    (
        "heat = compute_gradcam(model, preprocess(image, DIVIDE_255), best)",
        "heat = gradcam_logits(model, preprocess(image, DIVIDE_255), best)",
    ),
]


def main():
    try:
        with open(APP, encoding="utf-8-sig") as f:
            src = f.read()
    except FileNotFoundError:
        sys.exit(f"{APP} not found. Run this from the Smart_Plant_AI folder.")

    if "from app_helpers import" in src:
        sys.exit("app.py already contains the patch. Nothing to do.")

    out, failed = src, []
    for i, (old, new) in enumerate(REPLACEMENTS, 1):
        n = out.count(old)
        if n != 1:
            failed.append((i, n, old.strip().splitlines()[0][:70]))
        else:
            out = out.replace(old, new)

    if failed:
        print("PATCH NOT APPLIED - nothing was written. These parts did not match exactly once:")
        for i, n, first in failed:
            print(f"  part {i}: found {n} time(s): {first}")
        sys.exit(1)

    with open(BACKUP, "w", encoding="utf-8") as f:
        f.write(src)
    with open(APP, "w", encoding="utf-8") as f:
        f.write(out)
    print(f"OK: applied {len(REPLACEMENTS)} changes. Backup saved as {BACKUP}.")


if __name__ == "__main__":
    main()
