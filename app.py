import html
import io
import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

from app_helpers import check_schema, gradcam_logits, leaf_like_ratio, load_uploaded_image

BASE = Path(__file__).parent
MODEL_PATH = BASE / "plant_model_best.keras"
CLASS_NAMES_PATH = BASE / "class_names.json"
KNOWLEDGE_PATH = BASE / "knowledge.json"
IMG_SIZE = (224, 224)
DIVIDE_255 = False  # The model has Rescaling inside, so no extra division

# ---- Streamlit theme: auto-created if .streamlit/config.toml is missing ----
_CFG = BASE / ".streamlit" / "config.toml"
if not _CFG.exists():
    try:
        _CFG.parent.mkdir(exist_ok=True)
        _CFG.write_text(
            '[theme]\nbase = "light"\nprimaryColor = "#2e7d32"\nbackgroundColor = "#f6faf3"\n'
            'secondaryBackgroundColor = "#ffffff"\ntextColor = "#1f2d1f"\n\n'
            '[client]\ntoolbarMode = "minimal"\n\n[browser]\ngatherUsageStats = false\n',
            encoding="utf-8",
        )
    except OSError:
        pass

st.set_page_config(page_title="Smart Plant AI", page_icon="🌿", layout="wide")

# =====================================================================
#  Language selection (must come first: it controls text + direction)
# =====================================================================
if "lang" not in st.session_state:
    st.session_state.lang = "en"  # default language: "en" or "ar"


def _toggle_lang():
    st.session_state.lang = "ar" if st.session_state.lang == "en" else "en"


lang = st.session_state.lang
DIR, ALIGN = ("rtl", "right") if lang == "ar" else ("ltr", "left")
BTN_JUSTIFY = "flex-start" if lang == "ar" else "flex-end"

# =====================================================================
#  UI strings
# =====================================================================
T = {
    "en": {
        "settings": "⚙️ Settings",
        "chip_classes": "{n} classes",
        "chip_cam": "Grad-CAM heatmap",
        "chip_fast": "Instant results",
        "show_top": "Number of predictions shown",
        "show_cam": "🔥 Show heatmap (Grad-CAM)",
        "classes": "🌱 Supported diseases & plants: {n} classes",
        "tip": "💡 For best results: a single leaf, natural lighting, and a plain background.",
        "upload": "📤 Upload a plant image",
        "hero_p": "Upload a photo of a plant leaf and we'll identify the disease and how to treat it",
        "empty_title": "No image yet",
        "empty_body": "Choose a clear photo of a plant leaf with good lighting for a more accurate result.",
        "leaf_warn": "⚠️ The image doesn't have enough plant-colored area, so it may not be a plant leaf. The result may be unreliable.",
        "analyzing": "Analyzing...",
        "uploaded_caption": "Uploaded image",
        "unsure": "Uncertain ❓",
        "healthy": "Healthy ✅",
        "infected": "Infected ⚠️",
        "plant": "Plant",
        "condition": "Condition / Disease",
        "score": "Model confidence (Score)",
        "low_conf": "Model confidence is low. Try a clearer image of a single leaf with good lighting.",
        "score_note": "The confidence here is a raw model Score, not a calibrated probability. Use it as an indicator, not a guaranteed percentage.",
        "tabs": ["💊 Treatment", "🌱 About the plant", "📊 All predictions", "🔥 Grad-CAM"],
        "soil": "Soil",
        "watering": "Watering",
        "no_plant_info": "No information available about this plant.",
        "scores_note": "These numbers are model Scores, not calibrated probabilities.",
        "enable_cam": "Enable the heatmap from the sidebar.",
        "original": "Original image",
        "cam_title": "How to read the heatmap",
        "cam_body": "The red and yellow areas are the parts the model focused on to reach its result, while blue areas had little influence. If the focus is on spots or damage on the leaf, the model is looking in the right place. If the focus is on the background or the image edges, there may be a problem with the model or the data.",
        "cam_fail": "Couldn't generate the heatmap for this model.",
        "footer": "Results are for guidance only and rely on AI. They are not a substitute for consulting a qualified agronomist.",
        "missing": "Missing files next to app.py: ",
        "load_fail": "Couldn't load the project files (model, class names, or knowledge.json).",
        "incompat": "The model and the app files are not compatible:",
        "treat_title": "Treatment / Main recommendation",
        "symptoms": "Symptoms",
        "cause": "Cause",
        "prevention": "Disease-specific prevention",
        "keep_healthy": "🌿 How to keep it healthy",
        "steps_title": "🛠️ Practical steps now",
        "prevent_title": "🛡️ Future prevention",
        "consult_title": "📞 When to consult an agronomist?",
        "consult_items": [
            "If the infection has spread to more than a third of the plant or crop.",
            "If there's no improvement after one to two weeks of treatment.",
            "Before using any pesticide, to determine the right type, dose, and safety interval for your crop.",
        ],
        "general_note": "The recommendations above are general and approximate because model confidence is low. Try a clearer image to confirm the diagnosis.",
        "checkup": "Inspect the plant every 3 to 5 days and note any change (spots spreading, new leaves healthy or not).",
    },
    "ar": {
        "settings": "⚙️ إعدادات",
        "chip_classes": "{n} كلاس",
        "chip_cam": "خريطة Grad-CAM",
        "chip_fast": "نتيجة فورية",
        "show_top": "عدد التوقعات المعروضة",
        "show_cam": "🔥 عرض الخريطة الحرارية (Grad-CAM)",
        "classes": "🌱 عدد الأمراض والنباتات المدعومة: {n} كلاس",
        "tip": "💡 للنتيجة الأدق: صورة لورقة واحدة، إضاءة طبيعية، وخلفية بسيطة.",
        "upload": "📤 ارفع صورة النبات",
        "hero_p": "ارفع صورة ورقة النبات وهنعرف المرض وطريقة العلاج",
        "empty_title": "مفيش صورة لسه",
        "empty_body": "اختار صورة ورقة نبات واضحة وبإضاءة كويسة علشان النتيجة تبقى أدق.",
        "leaf_warn": "⚠️ الصورة ما فيهاش مساحة كفاية بألوان نباتية، ممكن تكون مش ورقة نبات. النتيجة ممكن تكون غير موثوقة.",
        "analyzing": "جاري التحليل...",
        "uploaded_caption": "الصورة المرفوعة",
        "unsure": "غير مؤكد ❓",
        "healthy": "سليم ✅",
        "infected": "مصاب ⚠️",
        "plant": "النبات",
        "condition": "الحالة / المرض",
        "score": "درجة ثقة الموديل (Score)",
        "low_conf": "ثقة الموديل منخفضة. جرب صورة أوضح لورقة واحدة وإضاءة كويسة.",
        "score_note": "درجة الثقة هنا Score خام من الموديل، مش احتمال مُعايَر. استخدمها كمؤشر مش كنسبة مضمونة.",
        "tabs": ["💊 العلاج", "🌱 عن النبات", "📊 كل التوقعات", "🔥 Grad-CAM"],
        "soil": "التربة",
        "watering": "الري",
        "no_plant_info": "مفيش معلومات عن النبات ده.",
        "scores_note": "الأرقام دي درجات (Scores) من الموديل، مش احتمالات مُعايَرة.",
        "enable_cam": "فعّل الخريطة الحرارية من السايد بار.",
        "original": "الصورة الأصلية",
        "cam_title": "إزاي تقرأ الخريطة؟",
        "cam_body": "المناطق الحمرا والصفرا هي الأجزاء اللي الموديل ركّز عليها علشان يوصل للنتيجة، والمناطق الزرقا ملهاش تأثير. لو التركيز على البقع أو التلف في الورقة يبقى الموديل بيبص في المكان الصح. ولو التركيز على الخلفية أو حواف الصورة يبقى في مشكلة في الموديل أو الداتا.",
        "cam_fail": "معرفتش أعمل الخريطة الحرارية للموديل ده.",
        "footer": "النتائج استرشادية وبتعتمد على الذكاء الاصطناعي، ومش بديل لاستشارة مهندس زراعي مختص.",
        "missing": "ملفات ناقصة جنب app.py: ",
        "load_fail": "معرفتش أحمّل ملفات المشروع (الموديل أو أسماء الكلاسات أو knowledge.json).",
        "incompat": "الموديل وملفات التطبيق مش متوافقين:",
        "treat_title": "العلاج / التوصية الأساسية",
        "symptoms": "الأعراض",
        "cause": "السبب",
        "prevention": "الوقاية الخاصة بالمرض",
        "keep_healthy": "🌿 إزاي تحافظ عليه",
        "steps_title": "🛠️ خطوات عملية الآن",
        "prevent_title": "🛡️ الوقاية مستقبلًا",
        "consult_title": "📞 متى تستشير مهندسًا زراعيًا؟",
        "consult_items": [
            "لو الإصابة انتشرت لأكثر من ثلث النبات أو المحصول.",
            "لو ما تحسنتش الحالة بعد أسبوع إلى أسبوعين من التطبيق.",
            "قبل استخدام أي مبيد، علشان يتحدد النوع والجرعة وفترة الأمان المناسبة لمحصولك.",
        ],
        "general_note": "التوصيات أعلاه عامة وتقريبية لأن ثقة الموديل منخفضة. جرب صورة أوضح لتأكيد التشخيص.",
        "checkup": "افحص النبات كل 3 إلى 5 أيام وسجّل التغيّر (انتشار البقع، أوراق جديدة سليمة أو لا).",
    },
}
t = T[lang]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap');
html, body, .stMarkdown, button, label, input { font-family: 'Cairo', sans-serif; }
.stApp { background: radial-gradient(1200px 500px at 50% -10%, #dff0d2 0%, rgba(223,240,210,0) 70%),
                     linear-gradient(180deg, #f1f8ea 0%, #ffffff 55%); }
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stToolbar"] { visibility: hidden; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] * { color: #1f2d1f; }
[data-testid="stFileUploaderFile"] * { color: #1f2d1f !important; }
.block-container { padding-top: 1rem; max-width: 1100px; }

@keyframes fadeUp { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
@keyframes floaty { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-8px); } }

/* ---------- Language button ---------- */
.st-key-lang_btn { display: flex; justify-content: __JUSTIFY__; }
.st-key-lang_btn button { background: #ffffff; color: #1b5e20; border: 1.5px solid #a5d6a7;
    border-radius: 999px; padding: .25rem 1.1rem; font-weight: 700;
    box-shadow: 0 2px 8px rgba(46, 125, 50, .12); transition: all .2s ease; }
.st-key-lang_btn button:hover { background: #2e7d32; color: #ffffff; border-color: #2e7d32;
    transform: translateY(-1px); box-shadow: 0 6px 16px rgba(46, 125, 50, .3); }
.st-key-lang_btn button:hover * { color: #ffffff !important; }
.st-key-lang_btn button * { color: inherit; }

/* ---------- Hero ---------- */
.hero { position: relative; overflow: hidden; padding: 34px 24px 28px; border-radius: 26px;
        text-align: center; margin: 4px 0 26px;
        background: radial-gradient(circle at 12% 20%, rgba(255,255,255,.18), transparent 42%),
                    radial-gradient(circle at 88% 85%, rgba(255,255,255,.12), transparent 45%),
                    linear-gradient(135deg, #1b5e20, #43a047);
        box-shadow: 0 14px 34px rgba(27, 94, 32, .30); }
.hero::after { content: "🍃"; position: absolute; font-size: 8rem; opacity: .10;
               inset-inline-end: 18px; bottom: -26px; transform: rotate(-18deg); }
.hero h1 { margin: 0; font-size: 2.5rem; color: #ffffff !important; font-weight: 800; letter-spacing: .3px; }
.hero p { margin: 8px 0 0; color: #e8f5e9 !important; font-size: 1.05rem; }
.chips { display: flex; gap: 10px; justify-content: center; flex-wrap: wrap; margin-top: 18px; }
.chip { background: rgba(255,255,255,.16); color: #ffffff; padding: 5px 15px; border-radius: 999px;
        font-size: .85rem; font-weight: 600; border: 1px solid rgba(255,255,255,.28); }

/* ---------- Cards ---------- */
.card { background: #ffffff; color: #1f2d1f; border-radius: 20px; padding: 20px 24px;
        box-shadow: 0 4px 18px rgba(31, 61, 31, .08); direction: __DIR__; text-align: __ALIGN__;
        margin-bottom: 16px; border: 1px solid #e3eedb; animation: fadeUp .45s ease both;
        transition: box-shadow .2s ease, transform .2s ease; }
.card:hover { box-shadow: 0 10px 26px rgba(31, 61, 31, .13); transform: translateY(-2px); }
.card h4 { margin: 0 0 12px; color: #1b5e20; font-weight: 800; font-size: 1.1rem; }
.card p { margin: 0; line-height: 1.9; color: #1f2d1f; }
.result { border-inline-start: 6px solid var(--c, #2e7d32); }
.tag { display: inline-block; background: #e8f5e9; color: #1b5e20; border-radius: 999px;
       padding: 4px 16px; font-size: .88rem; font-weight: 700; margin-bottom: 10px;
       border: 1px solid #c8e6c9; }
.note { background: #fffaf0; border: 1px solid #ffe082; color: #5d4a00; }
.label { color: #6b7a6b; font-size: .85rem; margin-bottom: 2px; }
.value { font-size: 1.3rem; font-weight: 800; margin-bottom: 12px; color: #1f2d1f; }

/* numbered steps */
.steps { list-style: none; margin: 0; padding: 0; counter-reset: s; }
.steps li { counter-increment: s; display: flex; gap: 12px; align-items: flex-start;
            margin-bottom: 10px; line-height: 1.8; color: #1f2d1f; }
.steps li::before { content: counter(s); flex: 0 0 26px; height: 26px; margin-top: 3px;
                    border-radius: 50%; background: #e8f5e9; color: #1b5e20; font-weight: 800;
                    font-size: .8rem; display: grid; place-items: center; }
.note .steps li::before { background: #ffecb3; color: #5d4a00; }

/* result card layout + confidence gauge */
.res-main { display: flex; justify-content: space-between; align-items: center; gap: 16px; }
.res-info { flex: 1; min-width: 0; }
.gauge-wrap { text-align: center; }
.gauge-wrap .label { margin-top: 6px; max-width: 120px; line-height: 1.3; }
.gauge { width: 104px; height: 104px; border-radius: 50%; position: relative; display: grid;
         place-items: center; margin: 0 auto;
         background: conic-gradient(var(--c, #2e7d32) calc(var(--p) * 1%), #e8f0e0 0); }
.gauge::before { content: ""; position: absolute; inset: 10px; background: #ffffff; border-radius: 50%; }
.gauge span { position: relative; font-weight: 800; font-size: 1.05rem; color: #1f2d1f; direction: ltr; }

.badge { display: inline-block; padding: 5px 16px; border-radius: 999px;
         font-weight: 700; font-size: .95rem; color: #ffffff; }
.ok { background: linear-gradient(135deg, #2e7d32, #66bb6a); }
.bad { background: linear-gradient(135deg, #e65100, #ff8f3a); }
.unsure { background: linear-gradient(135deg, #5f6d5f, #8a998a); }

.track { background: #e8f0e0; border-radius: 999px; height: 12px; overflow: hidden; direction: ltr; }
.fill { height: 100%; border-radius: 999px; }

/* predictions list */
.pred { margin-bottom: 16px; }
.pred:last-child { margin-bottom: 0; }
.pred-head { display: flex; align-items: center; gap: 10px; margin-bottom: 6px; font-size: .95rem; }
.pred-head .pname { flex: 1; font-weight: 600; }
.rank { width: 26px; height: 26px; border-radius: 50%; background: #e8f5e9; color: #1b5e20;
        font-weight: 800; font-size: .8rem; display: grid; place-items: center; flex: 0 0 26px; }
.pred-head b { direction: ltr; }

.empty { text-align: center; padding: 46px 20px; border: 2px dashed #c8e6c9; background: #fbfef9; }
.empty .icon { font-size: 3.4rem; display: inline-block; animation: floaty 3s ease-in-out infinite; }

/* ---------- Upload box ---------- */
[data-testid="stFileUploader"] section {
    background: #ffffff; border: 2px dashed #66bb6a; border-radius: 18px; padding: 1.3rem;
    transition: all .2s ease; }
[data-testid="stFileUploader"] section:hover { border-color: #2e7d32; background: #f7fbf4;
    box-shadow: 0 6px 18px rgba(46, 125, 50, .12); }
[data-testid="stFileUploader"] section * { color: #1f2d1f; }
[data-testid="stWidgetLabel"] p { color: #1b5e20 !important; font-weight: 700; font-size: 1.05rem; }

[data-testid="stFileUploader"] button {
    background: linear-gradient(135deg, #2e7d32, #66bb6a) !important; color: #ffffff !important;
    border: none !important; border-radius: 999px !important; font-weight: 700;
    padding: .45rem 1.3rem; box-shadow: 0 3px 10px rgba(46, 125, 50, .35); transition: all .2s ease; }
[data-testid="stFileUploader"] button:hover {
    background: linear-gradient(135deg, #1b5e20, #43a047) !important; transform: translateY(-1px); }
[data-testid="stFileUploader"] button * { color: #ffffff !important; fill: #ffffff !important; }

/* ---------- Images ---------- */
[data-testid="stImage"] img { border-radius: 20px; box-shadow: 0 8px 24px rgba(0, 0, 0, .15);
                              max-height: 460px; object-fit: contain; border: 4px solid #ffffff; }
[data-testid="stImageCaption"] { color: #6b7a6b; }

/* ---------- Tabs (pills) ---------- */
.stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: none; padding-bottom: 6px; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
.stTabs [data-baseweb="tab"] { background: #ffffff; border-radius: 999px; padding: 8px 20px;
                               font-weight: 700; color: #3b4d3b; border: 1px solid #dcebd2;
                               transition: all .2s ease; }
.stTabs [data-baseweb="tab"]:hover { border-color: #66bb6a; }
.stTabs [aria-selected="true"] { background: linear-gradient(135deg, #2e7d32, #43a047);
                                 color: #ffffff; border-color: transparent;
                                 box-shadow: 0 4px 12px rgba(46, 125, 50, .3); }
.stTabs [aria-selected="true"] * { color: #ffffff !important; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #ffffff 0%, #f3f9ee 100%);
                            border-right: 1px solid #e3eedb; }
[data-testid="stSidebar"] h2 { color: #1b5e20; font-weight: 800; }

.footer-note { text-align: center; color: #7a8a7a; font-size: .82rem;
               margin-top: 28px; padding-top: 14px; border-top: 1px solid #e3eedb; }
</style>
"""
st.markdown(
    CSS.replace("__DIR__", DIR).replace("__ALIGN__", ALIGN).replace("__JUSTIFY__", BTN_JUSTIFY),
    unsafe_allow_html=True,
)

# Language button (shows the language you can switch TO)
st.button("🌐 العربية" if lang == "en" else "🌐 English", key="lang_btn", on_click=_toggle_lang)


# =====================================================================
#  Model / data helpers
# =====================================================================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_json(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def get_class_names():
    data = load_json(CLASS_NAMES_PATH)
    if isinstance(data, dict):
        return [data[k] for k in sorted(data, key=lambda x: int(x))]
    return data


def preprocess(img, divide_255):
    img = ImageOps.exif_transpose(img).convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32)
    if divide_255:
        arr = arr / 255.0
    return np.expand_dims(arr, axis=0)


@st.cache_data(show_spinner=False)
def predict(_model, file_bytes, divide_255):
    """Cached, so changing the slider, options or language doesn't re-run the prediction."""
    img = Image.open(io.BytesIO(file_bytes))
    return _model.predict(preprocess(img, divide_255), verbose=0)[0]


def esc(text):
    return html.escape(str(text)).replace("\n", "<br>")


def conf_color(p):
    if p >= 0.8:
        return "#2e7d32"
    if p >= 0.5:
        return "#f9a825"
    return "#c62828"


def bar(p):
    return (
        f'<div class="track"><div class="fill" '
        f'style="width:{p * 100:.1f}%; background:{conf_color(p)}"></div></div>'
    )


# ---------------- Names (language aware) ----------------
def _clean(s):
    return s.replace("_", " ").replace("  ", " ").strip(" _")


def kb_text(d, key, default=None):
    """Pick the field for the current language: key_<lang> first, then key (or key_ar for Arabic)."""
    if lang == "ar":
        return d.get(f"{key}_ar") or d.get(key) or default
    return d.get(f"{key}_en") or d.get(key) or default


def plant_name(cls):
    info = kb.get("classes", {}).get(cls, {})
    plant_key = info.get("plant", "")
    plant_info = kb.get("plants", {}).get(plant_key, {})
    if lang == "ar":
        return plant_info.get("name_ar") or plant_key or _clean(cls.split("___")[0])
    return plant_info.get("name_en") or _clean(cls.split("___")[0])


def disease_name(cls):
    info = kb.get("classes", {}).get(cls, {})
    if lang == "ar":
        if info.get("disease_ar"):
            return info["disease_ar"]
    elif info.get("disease_en"):
        return info["disease_en"]
    parts = cls.split("___")
    if len(parts) > 1:
        return _clean(parts[1]).capitalize()
    return "-"


def display_name(cls):
    return f"{plant_name(cls)} - {disease_name(cls)}"


# ---------------- Grad-CAM ----------------
def _is_feature_map(layer):
    try:
        return len(layer.output.shape) == 4
    except Exception:
        return False


def compute_gradcam(model, x, class_idx):
    """Manual Grad-CAM, works with transfer learning models (base model inside a model)."""
    layers = [l for l in model.layers if not isinstance(l, tf.keras.layers.InputLayer)]
    nested_i = next((i for i, l in enumerate(layers) if isinstance(l, tf.keras.Model)), None)

    if nested_i is not None:
        base = layers[nested_i]
        last_conv = [l for l in base.layers if _is_feature_map(l)][-1]
        conv_model = tf.keras.Model(base.inputs, [last_conv.output, base.output])
        pre, post = layers[:nested_i], layers[nested_i + 1:]
    else:
        conv_i = max(i for i, l in enumerate(layers) if _is_feature_map(l))
        conv_model = None
        pre, post = layers[: conv_i + 1], layers[conv_i + 1:]

    with tf.GradientTape() as tape:
        h = tf.convert_to_tensor(x)
        for l in pre:
            h = l(h)
        if conv_model is not None:
            conv_out, h = conv_model(h)
        else:
            conv_out = h
        for l in post:
            h = l(h)
        loss = h[:, class_idx]

    grads = tape.gradient(loss, conv_out)
    if grads is None:
        raise RuntimeError("Could not compute gradients for this model architecture")
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heat = tf.nn.relu(tf.reduce_sum(conv_out[0] * pooled, axis=-1)).numpy()
    if heat.max() > 0:
        heat = heat / heat.max()
    return heat


def overlay_heatmap(img, heat, alpha=0.45):
    base = np.array(ImageOps.exif_transpose(img).convert("RGB").resize(IMG_SIZE), dtype=np.float32)
    v = np.array(
        Image.fromarray((heat * 255).astype(np.uint8)).resize(IMG_SIZE, Image.BICUBIC),
        dtype=np.float32,
    ) / 255.0
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    color = np.stack([r, g, b], axis=-1) * 255
    out = (1 - alpha) * base + alpha * color
    return Image.fromarray(out.astype(np.uint8))


# =====================================================================
#  Load files
# =====================================================================
_missing = [p.name for p in (MODEL_PATH, CLASS_NAMES_PATH, KNOWLEDGE_PATH) if not p.exists()]
if _missing:
    st.error(t["missing"] + ", ".join(_missing))
    st.stop()

try:
    model = load_model()
    class_names = get_class_names()
    kb = load_json(KNOWLEDGE_PATH)
except Exception as e:
    st.error(t["load_fail"])
    st.caption(f"{type(e).__name__}: {e}")
    st.stop()

_problems = check_schema(model, class_names, IMG_SIZE)
if _problems:
    st.error(t["incompat"])
    for _p in _problems:
        st.write("- " + _p)
    st.stop()


# =====================================================================
#  General recommendations by problem type (both languages)
# =====================================================================
GENERAL = {
    "en": {
        "healthy": {
            "tag": "Healthy plant ✅",
            "what": "The leaf looks healthy. The goal here is to keep it healthy and prevent problems early.",
            "steps": [
                "Water regularly according to the plant's needs: soil moist but not soggy, ideally in the early morning at the roots.",
                "Provide enough light and good ventilation, and keep space between plants.",
                "Fertilize with a balanced fertilizer (NPK) or well-rotted organic fertilizer in moderate amounts, and avoid excess nitrogen.",
                "Check leaves on both sides once a week to catch spots or insects early.",
                "Remove dry or old leaves and dispose of them away from the plant.",
            ],
            "prevent": [
                "Avoid wetting leaves at night; drip irrigation is better than spraying.",
                "Sterilize pruning tools with alcohol between plants.",
                "Practice crop rotation and don't plant the same crop in the same spot season after season.",
                "Buy certified, disease-free seedlings and seeds.",
            ],
        },
        "fungal": {
            "tag": "Likely a fungal disease 🍄",
            "what": "Fungal diseases spread with high humidity, wet leaves, and plant crowding.",
            "steps": [
                "Isolate the infected plant from healthy ones if possible.",
                "Remove infected leaves and parts with a sterilized tool (70% alcohol) and dispose of them in a sealed bag, not in compost.",
                "Water at the roots, avoid spraying water on leaves, and improve airflow with light pruning.",
                "Use a suitable fungicide registered for this crop (copper or sulfur-based, depending on the disease), and follow the dose and pre-harvest interval on the label.",
                "Repeat spraying after 7 to 10 days if needed, and watch the new leaves.",
            ],
            "prevent": [
                "Choose resistant varieties and healthy seedlings.",
                "Keep proper planting distances for air circulation.",
                "Clean up fallen leaves and crop residue promptly.",
                "Rotate crops and avoid evening watering.",
            ],
        },
        "bacterial": {
            "tag": "Likely a bacterial disease 🦠",
            "what": "Bacterial diseases spread through water, splashes, and contaminated tools. Fungicides alone won't cure them.",
            "steps": [
                "Isolate the infected plant and avoid touching it while wet so you don't spread the infection.",
                "Remove infected parts with a sterilized tool and dispose of them away from the field or garden.",
                "Stop overhead sprinkling completely and water at the roots only.",
                "Copper compounds reduce spread but are not a final cure. Ask an agronomist for the right product and dose.",
                "In severe infections, removing the infected plant is better to protect the rest.",
            ],
            "prevent": [
                "Use disease-free seeds and seedlings.",
                "Sterilize tools and hands between plants.",
                "Don't work in the field while plants are wet.",
                "Practice crop rotation for two seasons or more.",
            ],
        },
        "viral": {
            "tag": "Likely a viral disease 🧬",
            "what": "Viruses have no direct cure. Focus on preventing spread and controlling the insects that carry them (whiteflies and aphids).",
            "steps": [
                "Uproot severely infected plants and dispose of them in a sealed bag before the infection spreads.",
                "Control carrier insects with yellow sticky traps, insecticidal soap, or neem oil.",
                "Sterilize tools and hands after handling an infected plant.",
                "Don't take seeds or cuttings from an infected plant.",
                "Plant healthy seedlings and monitor neighboring plants regularly.",
            ],
            "prevent": [
                "Choose virus-resistant varieties.",
                "Use protective nets in greenhouse growing.",
                "Remove weeds that host the carrier insects.",
            ],
        },
        "pest": {
            "tag": "Pest infestation (mites / spiders) 🕷️",
            "what": "Mites and spider mites multiply quickly in hot, dry weather and show up on the underside of the leaf.",
            "steps": [
                "Check the underside of leaves and spray water forcefully to knock off mites and eggs.",
                "Use insecticidal soap or neem oil on both sides of the leaves and repeat every 5 to 7 days.",
                "Remove heavily infested leaves and dispose of them away from the plant.",
                "If the infestation is severe, consult an agronomist to choose a suitable miticide and rotate products to avoid resistance.",
            ],
            "prevent": [
                "Avoid water stress and extreme dryness.",
                "Keep moderate humidity around the plant.",
                "Protect the pest's natural enemies and avoid overusing broad-spectrum pesticides.",
            ],
        },
        "hlb": {
            "tag": "Citrus greening (HLB) ⚠️",
            "what": "A serious bacterial disease spread by the psyllid insect with no known cure so far. Handling it is about management and prevention.",
            "steps": [
                "Notify an agronomist or your local agricultural authority immediately to confirm the infection through lab testing.",
                "Control the carrier insect (psyllid) in coordination with a specialist, and use sticky traps for monitoring.",
                "Confirmed infected trees are usually removed to protect the rest, under a specialist's guidance.",
                "Fertilizing and care reduce symptoms but are not a cure.",
            ],
            "prevent": [
                "Plant only certified, disease-free seedlings.",
                "Monitor new trees regularly.",
                "Don't move branches or seedlings from infected areas.",
            ],
        },
        "other": {
            "tag": "Needs follow-up 🔍",
            "what": "There is no specific category for this class. These are general guidelines for handling any plant problem.",
            "steps": [
                "Isolate the infected plant and remove heavily infected leaves with a sterilized tool.",
                "Improve ventilation, and water at the roots instead of spraying the leaves.",
                "Photograph the problem from several angles and consult an agronomist to confirm the diagnosis before using any pesticide.",
                "__CHECKUP__",
            ],
            "prevent": [
                "Sterilize tools regularly.",
                "Avoid crowding and increase ventilation.",
                "Rotate crops and check plants weekly.",
            ],
        },
    },
    "ar": {
        "healthy": {
            "tag": "نبات سليم ✅",
            "what": "الورقة تبدو سليمة. الهدف هنا الحفاظ على الصحة والوقاية بدري.",
            "steps": [
                "اسقِ بانتظام حسب احتياج النبات: التربة رطبة مش غرقانة، والأفضل الري في الصباح الباكر عند الجذور.",
                "وفّر إضاءة كافية وتهوية جيدة، وسيب مسافات بين النباتات.",
                "سمّد بسماد متوازن (NPK) أو سماد عضوي متحلل بجرعات معتدلة، وتجنب الإفراط في النيتروجين.",
                "افحص الأوراق من الوجهين مرة أسبوعيًا علشان تلاحظ أي بقع أو حشرات بدري.",
                "اقطع الأوراق الجافة أو القديمة وتخلص منها بعيدًا عن النبات.",
            ],
            "prevent": [
                "تجنب بلل الأوراق ليلًا، والري بالتنقيط أفضل من الرش.",
                "عقّم أدوات التقليم بالكحول بين نبات وآخر.",
                "طبّق دورة زراعية ولا تزرع نفس المحصول في نفس المكان موسم بعد موسم.",
                "اشترِ شتلات وبذور معتمدة وخالية من الأمراض.",
            ],
        },
        "fungal": {
            "tag": "غالبًا مرض فطري 🍄",
            "what": "الأمراض الفطرية بتنتشر مع الرطوبة العالية والأوراق المبتلة والتزاحم بين النباتات.",
            "steps": [
                "اعزل النبات المصاب بعيدًا عن السليم لو أمكن.",
                "اقطع الأوراق والأجزاء المصابة بأداة معقّمة (كحول 70%) وتخلص منها في كيس مغلق، ولا تضعها في السماد العضوي.",
                "اسقِ عند الجذور وتجنب رش الماء على الأوراق، وحسّن التهوية بالتقليم الخفيف.",
                "استخدم مبيدًا فطريًا مناسبًا ومسجّلًا لهذا المحصول (نحاسي أو كبريتي بحسب المرض)، والتزم بالجرعة وفترة الأمان المكتوبة على العبوة.",
                "كرر الرش بعد 7 إلى 10 أيام لو لزم الأمر، وتابع الأوراق الجديدة.",
            ],
            "prevent": [
                "اختر أصنافًا مقاومة وشتلات سليمة.",
                "امسك مسافات زراعة مناسبة لدوران الهواء.",
                "نظّف الأوراق المتساقطة وبقايا المحصول أولًا بأول.",
                "نفّذ دورة زراعية وتجنب الري المسائي.",
            ],
        },
        "bacterial": {
            "tag": "غالبًا مرض بكتيري 🦠",
            "what": "الأمراض البكتيرية بتنتقل بالماء والرذاذ والأدوات الملوثة، والمبيدات الفطرية لوحدها مش بتعالجها.",
            "steps": [
                "اعزل النبات المصاب وتجنب لمسه وهو مبلول حتى لا تنقل العدوى.",
                "اقطع الأجزاء المصابة بأداة معقّمة وتخلص منها بعيدًا عن الحقل أو الحديقة.",
                "أوقف الري بالرش تمامًا واسقِ عند الجذور فقط.",
                "المركّبات النحاسية بتقلل الانتشار لكنها مش علاج نهائي. اسأل مهندسًا زراعيًا عن المنتج المناسب والجرعة.",
                "في الإصابات الشديدة، التخلص من النبات المصاب أفضل لحماية الباقي.",
            ],
            "prevent": [
                "استخدم بذورًا وشتلات خالية من المرض.",
                "عقّم الأدوات والأيدي بين النباتات.",
                "لا تعمل في الحقل والنباتات مبلولة.",
                "طبّق دورة زراعية لمدة موسمين أو أكثر.",
            ],
        },
        "viral": {
            "tag": "غالبًا مرض فيروسي 🧬",
            "what": "الفيروسات ملهاش علاج مباشر، والتركيز يكون على منع الانتشار ومكافحة الحشرات الناقلة (الذبابة البيضاء والمن).",
            "steps": [
                "اقلع النباتات المصابة بشدة وتخلص منها في كيس مغلق قبل ما العدوى تنتقل.",
                "كافح الحشرات الناقلة بالمصائد الصفراء اللاصقة والصابون الزراعي أو زيت النيم.",
                "عقّم الأدوات والأيدي بعد التعامل مع النبات المصاب.",
                "لا تأخذ بذورًا أو عُقلًا من نبات مصاب.",
                "ازرع شتلات صحية وراقب النباتات المجاورة بشكل دوري.",
            ],
            "prevent": [
                "اختر أصنافًا مقاومة للفيروس.",
                "استخدم الشباك الواقية في الزراعات المحمية.",
                "أزل الحشائش اللي بتعيش عليها الحشرات الناقلة.",
            ],
        },
        "pest": {
            "tag": "إصابة بآفة (حلم / عناكب) 🕷️",
            "what": "الحلم والعناكب بتتكاثر بسرعة في الجو الحار الجاف، وبتظهر على الوجه السفلي للورقة.",
            "steps": [
                "افحص الوجه السفلي للأوراق وارش الماء بقوة لإسقاط الحلم والبيض.",
                "استخدم الصابون الزراعي أو زيت النيم على الوجهين وكرر الرش كل 5 إلى 7 أيام.",
                "اقطع الأوراق شديدة الإصابة وتخلص منها بعيدًا.",
                "لو الإصابة شديدة، استشر مهندسًا زراعيًا لاختيار مبيد أكاروسي مناسب وبدّل بين المواد لتجنب المقاومة.",
            ],
            "prevent": [
                "تجنب الإجهاد المائي والجفاف الشديد.",
                "حافظ على رطوبة معتدلة حول النبات.",
                "حافظ على الأعداء الطبيعية للآفة وتجنب الإفراط في المبيدات واسعة الطيف.",
            ],
        },
        "hlb": {
            "tag": "اخضرار الحمضيات (HLB) ⚠️",
            "what": "مرض بكتيري خطير بتنقله حشرة psyllid ومفيش له علاج شافٍ حتى الآن، والتعامل معه بيكون بالإدارة والوقاية.",
            "steps": [
                "بلّغ مهندسًا زراعيًا أو الجهة الزراعية المختصة في منطقتك فورًا لتأكيد الإصابة بالتحليل.",
                "كافح الحشرة الناقلة (psyllid) بالتنسيق مع مختص، واستخدم المصائد اللاصقة للمراقبة.",
                "الأشجار المؤكد إصابتها غالبًا يتم إزالتها لحماية باقي الأشجار، ويتم ذلك بتوجيه من المختص.",
                "التسميد والعناية بتخفف الأعراض لكنها مش علاج للمرض.",
            ],
            "prevent": [
                "ازرع شتلات معتمدة وخالية من المرض فقط.",
                "راقب الأشجار الجديدة بشكل دوري.",
                "لا تنقل أفرع أو شتلات من مناطق مصابة.",
            ],
        },
        "other": {
            "tag": "إصابة تحتاج متابعة 🔍",
            "what": "لا يوجد تصنيف محدد لهذا الكلاس، وهذه إرشادات عامة للتعامل مع أي إصابة نباتية.",
            "steps": [
                "اعزل النبات المصاب وتخلص من الأوراق شديدة الإصابة بأداة معقّمة.",
                "حسّن التهوية، واسقِ عند الجذور بدل الرش على الأوراق.",
                "صوّر الإصابة من عدة زوايا وراجع مهندسًا زراعيًا لتأكيد التشخيص قبل استخدام أي مبيد.",
                "__CHECKUP__",
            ],
            "prevent": [
                "عقّم الأدوات بانتظام.",
                "تجنب التزاحم وزوّد التهوية.",
                "طبّق دورة زراعية وراقب النباتات أسبوعيًا.",
            ],
        },
    },
}


def classify_problem(class_name):
    n = class_name.lower()
    if "healthy" in n:
        return "healthy"
    if "haunglongbing" in n or "greening" in n:
        return "hlb"
    if "virus" in n or "mosaic" in n or "curl" in n:
        return "viral"
    if "mite" in n or "spider" in n:
        return "pest"
    if "bacterial" in n:
        return "bacterial"
    fungal_keys = ("rust", "scab", "mildew", "blight", "rot", "mold", "spot", "scorch",
                   "measles", "esca", "septoria", "cercospora")
    if any(k in n for k in fungal_keys):
        return "fungal"
    return "other"


def as_list_html(items):
    if isinstance(items, str):
        items = [items]
    items = [t["checkup"] if i == "__CHECKUP__" else i for i in items]
    return '<ol class="steps">' + "".join(f"<li>{esc(i)}</li>" for i in items) + "</ol>"


def render_recommendations(info, class_name, conf):
    cat = classify_problem(class_name)
    g = GENERAL[lang][cat]

    # 1) Specific treatment from knowledge.json
    treatment = kb_text(info, "treatment")
    if treatment:
        st.markdown(
            f'<div class="card"><h4>{t["treat_title"]}</h4><p>{esc(treatment)}</p></div>',
            unsafe_allow_html=True,
        )

    # 2) Specific symptoms / cause / prevention if present in knowledge.json
    for key, title in (("symptoms", t["symptoms"]), ("cause", t["cause"]), ("prevention", t["prevention"])):
        val = kb_text(info, key)
        if val:
            body = as_list_html(val) if isinstance(val, list) else f"<p>{esc(val)}</p>"
            st.markdown(f'<div class="card"><h4>{title}</h4>{body}</div>', unsafe_allow_html=True)

    # 3) Problem type
    st.markdown(
        f'<div class="card"><span class="tag">{g["tag"]}</span><p>{esc(g["what"])}</p></div>',
        unsafe_allow_html=True,
    )

    # 4) Practical steps + prevention side by side
    c1, c2 = st.columns(2, gap="medium")
    steps_title = t["keep_healthy"] if cat == "healthy" else t["steps_title"]
    c1.markdown(
        f'<div class="card"><h4>{steps_title}</h4>{as_list_html(g["steps"])}</div>',
        unsafe_allow_html=True,
    )
    c2.markdown(
        f'<div class="card"><h4>{t["prevent_title"]}</h4>{as_list_html(g["prevent"])}</div>',
        unsafe_allow_html=True,
    )

    # 5) When to consult a specialist
    if cat != "healthy":
        st.markdown(
            f'<div class="card note"><h4 style="color:#5d4a00">{t["consult_title"]}</h4>'
            + as_list_html(t["consult_items"] + ["__CHECKUP__"])
            + "</div>",
            unsafe_allow_html=True,
        )
    if conf < 0.6:
        st.info(t["general_note"])


# =====================================================================
#  Page
# =====================================================================
st.markdown(
    f'<div class="hero"><h1>🌿 Smart Plant AI</h1><p>{t["hero_p"]}</p>'
    '<div class="chips">'
    f'<span class="chip">🌱 {t["chip_classes"].format(n=len(class_names))}</span>'
    f'<span class="chip">🔥 {t["chip_cam"]}</span>'
    f'<span class="chip">⚡ {t["chip_fast"]}</span>'
    "</div></div>",
    unsafe_allow_html=True,
)

# ---------------- Sidebar (language radio is already at the top) ----------------
with st.sidebar:
    st.header(t["settings"])
    show_top = st.slider(t["show_top"], 1, 5, 3, key="show_top")
    show_cam = st.checkbox(t["show_cam"], value=True, key="show_cam")
    st.divider()
    st.caption(t["classes"].format(n=len(class_names)))
    st.caption(t["tip"])

uploaded = st.file_uploader(t["upload"], type=["jpg", "jpeg", "png"], key="uploader")

if uploaded is None:
    st.markdown(
        '<div class="card empty"><div class="icon">🍃</div>'
        f'<h4>{t["empty_title"]}</h4><p>{t["empty_body"]}</p></div>',
        unsafe_allow_html=True,
    )
    st.stop()

image, file_bytes, _err = load_uploaded_image(uploaded.getvalue())
if _err:
    st.error(_err)
    st.stop()

if leaf_like_ratio(image) < 0.15:
    st.warning(t["leaf_warn"])

with st.spinner(t["analyzing"]):
    probs = predict(model, file_bytes, DIVIDE_255)

top_idx = np.argsort(probs)[::-1][:show_top]
best = int(top_idx[0])
best_name = class_names[best]
conf = float(probs[best])

info = kb.get("classes", {}).get(best_name, {})
plant_info = kb.get("plants", {}).get(info.get("plant", ""), {})
healthy = "healthy" in best_name.lower()

# ---------------- Image + result ----------------
col_img, col_res = st.columns([1, 1], gap="large")

with col_img:
    st.image(image, caption=t["uploaded_caption"], width="stretch")

with col_res:
    if conf < 0.5:
        badge_cls, badge_txt = "unsure", t["unsure"]
    elif healthy:
        badge_cls, badge_txt = "ok", t["healthy"]
    else:
        badge_cls, badge_txt = "bad", t["infected"]
    st.markdown(
        f'<div class="card result" style="--c:{conf_color(conf)}">'
        f'<span class="badge {badge_cls}">{badge_txt}</span>'
        '<div class="res-main"><div class="res-info">'
        f'<div class="label" style="margin-top:14px">{t["plant"]}</div>'
        f'<div class="value">{esc(plant_name(best_name))}</div>'
        f'<div class="label">{t["condition"]}</div>'
        f'<div class="value">{esc(disease_name(best_name))}</div></div>'
        f'<div class="gauge-wrap"><div class="gauge" style="--p:{conf * 100:.1f}">'
        f'<span>{conf * 100:.1f}%</span></div>'
        f'<div class="label">{t["score"]}</div></div>'
        "</div></div>",
        unsafe_allow_html=True,
    )
    if conf < 0.6:
        st.warning(t["low_conf"])
    st.caption(t["score_note"])

# ---------------- Details ----------------
tab1, tab2, tab3, tab4 = st.tabs(t["tabs"])

with tab1:
    render_recommendations(info, best_name, conf)

with tab2:
    if plant_info:
        st.markdown(
            f'<div class="card"><h4>{t["soil"]}</h4>'
            f'<p>{esc(kb_text(plant_info, "soil", "-"))}</p></div>'
            f'<div class="card"><h4>{t["watering"]}</h4>'
            f'<p>{esc(kb_text(plant_info, "watering", "-"))}</p></div>',
            unsafe_allow_html=True,
        )
    else:
        st.info(t["no_plant_info"])

with tab3:
    st.caption(t["scores_note"])
    rows = ""
    for rank, i in enumerate(top_idx, start=1):
        p = float(probs[int(i)])
        rows += (
            '<div class="pred"><div class="pred-head">'
            f'<span class="rank">{rank}</span>'
            f'<span class="pname">{esc(display_name(class_names[int(i)]))}</span>'
            f"<b>{p * 100:.1f}%</b></div>{bar(p)}</div>"
        )
    st.markdown(f'<div class="card">{rows}</div>', unsafe_allow_html=True)

with tab4:
    if not show_cam:
        st.info(t["enable_cam"])
    else:
        try:
            heat = gradcam_logits(model, preprocess(image, DIVIDE_255), best)
            overlay = overlay_heatmap(image, heat)
            c1, c2 = st.columns(2)
            c1.image(
                ImageOps.exif_transpose(image).convert("RGB").resize(IMG_SIZE),
                caption=t["original"],
                width="stretch",
            )
            c2.image(overlay, caption="Grad-CAM", width="stretch")
            st.markdown(
                f'<div class="card"><h4>{t["cam_title"]}</h4><p>{t["cam_body"]}</p></div>',
                unsafe_allow_html=True,
            )
        except Exception as e:
            st.error(t["cam_fail"])
            st.caption(f"{type(e).__name__}: {e}")

st.markdown(f'<div class="footer-note">{t["footer"]}</div>', unsafe_allow_html=True)