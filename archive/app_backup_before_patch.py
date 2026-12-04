import html
import io
import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

BASE = Path(__file__).parent
MODEL_PATH = BASE / "plant_model_best.keras"
CLASS_NAMES_PATH = BASE / "class_names.json"
KNOWLEDGE_PATH = BASE / "knowledge.json"
IMG_SIZE = (224, 224)
DIVIDE_255 = False  # الموديل فيه Rescaling جواه، فمفيش قسمة إضافية

# ---- ثيم Streamlit: لو ملف .streamlit/config.toml مش موجود، بيتعمل تلقائيًا (يظهر من التشغيل الجاي) ----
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

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap');
html, body, .stMarkdown, button, label, input { font-family: 'Cairo', sans-serif; }
.stApp { background: linear-gradient(180deg, #eef7e6 0%, #ffffff 45%); }
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stToolbar"] { visibility: hidden; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] * { color: #1f2d1f; }
[data-testid="stFileUploaderFile"] * { color: #1f2d1f !important; }
.block-container { padding-top: 1.6rem; max-width: 1100px; }

/* ---------- الهيدر ---------- */
.hero { background: linear-gradient(135deg, #1b5e20, #43a047); padding: 30px 24px;
        border-radius: 22px; text-align: center; margin-bottom: 26px;
        box-shadow: 0 10px 28px rgba(27, 94, 32, .28); }
.hero h1 { margin: 0; font-size: 2.4rem; color: #ffffff !important; font-weight: 800; }
.hero p { margin: 8px 0 0; color: #e8f5e9 !important; font-size: 1.05rem; }

/* ---------- البطاقات ---------- */
.card { background: #ffffff; color: #1f2d1f; border-radius: 18px; padding: 20px 22px;
        box-shadow: 0 3px 14px rgba(0, 0, 0, .08); direction: rtl; text-align: right;
        margin-bottom: 16px; border: 1px solid #e3eedb; }
.card h4 { margin: 0 0 10px; color: #1b5e20; font-weight: 700; }
.card p { margin: 0; line-height: 1.9; color: #1f2d1f; }
.result { border-right: 6px solid var(--c, #2e7d32); }
.card ol, .card ul { margin: 0; padding-right: 22px; padding-left: 0; line-height: 1.95; color: #1f2d1f; }
.card li { margin-bottom: 6px; }
.tag { display: inline-block; background: #e8f5e9; color: #1b5e20; border-radius: 999px;
       padding: 3px 14px; font-size: .85rem; font-weight: 700; margin-bottom: 10px; }
.note { background: #fff8e1; border: 1px solid #ffe082; color: #5d4a00; }
.label { color: #6b7a6b; font-size: .85rem; margin-bottom: 2px; }
.value { font-size: 1.25rem; font-weight: 700; margin-bottom: 14px; color: #1f2d1f; }

.badge { display: inline-block; padding: 5px 16px; border-radius: 999px;
         font-weight: 700; font-size: .95rem; color: #ffffff; }
.ok { background: #2e7d32; }
.bad { background: #e65100; }
.unsure { background: #6d7b6d; }

.track { background: #e8f0e0; border-radius: 999px; height: 12px; overflow: hidden; direction: ltr; }
.fill { height: 100%; border-radius: 999px; }
.row { display: flex; justify-content: space-between; direction: ltr;
       font-size: .92rem; margin: 10px 0 4px; color: #1f2d1f; }
.empty { text-align: center; padding: 40px 20px; }
.empty .icon { font-size: 3rem; }

/* ---------- صندوق الرفع ---------- */
[data-testid="stFileUploader"] section {
    background: #ffffff; border: 2px dashed #66bb6a; border-radius: 16px; padding: 1.1rem;
    transition: all .2s ease; }
[data-testid="stFileUploader"] section:hover { border-color: #2e7d32; background: #f7fbf4; }
[data-testid="stFileUploader"] section * { color: #1f2d1f; }
[data-testid="stWidgetLabel"] p { color: #1b5e20 !important; font-weight: 700; font-size: 1.05rem; }


/* ---------- زر رفع الصورة ---------- */
[data-testid="stFileUploader"] button {
    background: linear-gradient(135deg, #2e7d32, #66bb6a) !important; color: #ffffff !important;
    border: none !important; border-radius: 999px !important; font-weight: 700;
    padding: .45rem 1.3rem; box-shadow: 0 3px 10px rgba(46, 125, 50, .35); transition: all .2s ease; }
[data-testid="stFileUploader"] button:hover {
    background: linear-gradient(135deg, #1b5e20, #43a047) !important; transform: translateY(-1px); }
[data-testid="stFileUploader"] button * { color: #ffffff !important; fill: #ffffff !important; }

/* ---------- الصور ---------- */
[data-testid="stImage"] img { border-radius: 16px; box-shadow: 0 6px 20px rgba(0, 0, 0, .14);
                              max-height: 460px; object-fit: contain; }
[data-testid="stImageCaption"] { color: #6b7a6b; }

/* ---------- التبويبات ---------- */
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 2px solid #dcebd2; }
.stTabs [data-baseweb="tab"] { background: #ffffff; border-radius: 12px 12px 0 0;
                               padding: 8px 18px; font-weight: 600; color: #3b4d3b; }
.stTabs [aria-selected="true"] { background: #e8f5e9; color: #1b5e20; }

/* ---------- الشريط الجانبي ---------- */
[data-testid="stSidebar"] { background: #ffffff; border-left: 1px solid #e3eedb; }
[data-testid="stSidebar"] h2 { color: #1b5e20; font-weight: 800; }

.footer-note { text-align: center; color: #7a8a7a; font-size: .82rem;
               margin-top: 28px; padding-top: 14px; border-top: 1px solid #e3eedb; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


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
    """بتتخزن النتيجة، فتغيير السلايدر أو الخيارات مش بيعيد التنبؤ من الصفر."""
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


def display_name(cls):
    """اسم عربي مقروء للكلاس بدل الاسم التقني."""
    info = kb.get("classes", {}).get(cls, {})
    plant = kb.get("plants", {}).get(info.get("plant", ""), {}).get("name_ar", info.get("plant", ""))
    disease = info.get("disease_ar")
    return f"{plant} - {disease}" if plant and disease else cls.replace("___", " - ").replace("_", " ")


def _is_feature_map(layer):
    try:
        return len(layer.output.shape) == 4
    except Exception:
        return False


def compute_gradcam(model, x, class_idx):
    """Grad-CAM يدوي، شغال مع موديلات transfer learning (base model جوه موديل)."""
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
        raise RuntimeError("مقدرتش أحسب الـ gradients لبنية الموديل ده")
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


model = load_model()
class_names = get_class_names()
kb = load_json(KNOWLEDGE_PATH)


# ---------------- التوصيات العامة حسب نوع المشكلة ----------------
CHECKUP = "افحص النبات كل 3 إلى 5 أيام وسجّل التغيّر (انتشار البقع، أوراق جديدة سليمة أو لا)."
GENERAL = {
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
            CHECKUP,
        ],
        "prevent": [
            "عقّم الأدوات بانتظام.",
            "تجنب التزاحم وزوّد التهوية.",
            "طبّق دورة زراعية وراقب النباتات أسبوعيًا.",
        ],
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
                   "measles", "esca", "mildew", "septoria", "cercospora")
    if any(k in n for k in fungal_keys):
        return "fungal"
    return "other"


def as_list_html(items):
    if isinstance(items, str):
        items = [items]
    return "<ol>" + "".join(f"<li>{esc(i)}</li>" for i in items) + "</ol>"


def render_recommendations(info, class_name, conf):
    cat = classify_problem(class_name)
    g = GENERAL[cat]

    # 1) العلاج المخصص من knowledge.json
    treatment = info.get("treatment")
    if treatment:
        st.markdown(
            f'<div class="card"><h4>العلاج / التوصية الأساسية</h4><p>{esc(treatment)}</p></div>',
            unsafe_allow_html=True,
        )

    # 2) أعراض ووقاية مخصصة لو موجودة في knowledge.json
    for key, title in (("symptoms", "الأعراض"), ("cause", "السبب"), ("prevention", "الوقاية الخاصة بالمرض")):
        val = info.get(key)
        if val:
            body = as_list_html(val) if isinstance(val, list) else f"<p>{esc(val)}</p>"
            st.markdown(f'<div class="card"><h4>{title}</h4>{body}</div>', unsafe_allow_html=True)

    # 3) نوع المشكلة
    st.markdown(
        f'<div class="card"><span class="tag">{g["tag"]}</span><p>{esc(g["what"])}</p></div>',
        unsafe_allow_html=True,
    )

    # 4) خطوات عملية + وقاية جنب بعض
    c1, c2 = st.columns(2, gap="medium")
    steps_title = "🌿 إزاي تحافظ عليه" if cat == "healthy" else "🛠️ خطوات عملية الآن"
    c1.markdown(
        f'<div class="card"><h4>{steps_title}</h4>{as_list_html(g["steps"])}</div>',
        unsafe_allow_html=True,
    )
    c2.markdown(
        f'<div class="card"><h4>🛡️ الوقاية مستقبلًا</h4>{as_list_html(g["prevent"])}</div>',
        unsafe_allow_html=True,
    )

    # 5) متى تستشير مختص
    if cat != "healthy":
        st.markdown(
            '<div class="card note"><h4 style="color:#5d4a00">📞 متى تستشير مهندسًا زراعيًا؟</h4>'
            + as_list_html([
                "لو الإصابة انتشرت لأكثر من ثلث النبات أو المحصول.",
                "لو ما تحسنتش الحالة بعد أسبوع إلى أسبوعين من التطبيق.",
                "قبل استخدام أي مبيد، علشان يتحدد النوع والجرعة وفترة الأمان المناسبة لمحصولك.",
                CHECKUP,
            ])
            + "</div>",
            unsafe_allow_html=True,
        )
    if conf < 0.6:
        st.info("التوصيات أعلاه عامة وتقريبية لأن ثقة الموديل منخفضة. جرب صورة أوضح لتأكيد التشخيص.")


# ---------------- الهيدر ----------------
st.markdown(
    '<div class="hero"><h1>🌿 Smart Plant AI</h1>'
    "<p>ارفع صورة ورقة النبات وهنعرف المرض وطريقة العلاج</p></div>",
    unsafe_allow_html=True,
)

# ---------------- السايد بار ----------------
with st.sidebar:
    st.header("⚙️ إعدادات")
    show_top = st.slider("عدد التوقعات المعروضة", 1, 5, 3)
    show_cam = st.checkbox("🔥 عرض الخريطة الحرارية (Grad-CAM)", value=True)
    st.divider()
    st.caption(f"🌱 عدد الأمراض والنباتات المدعومة: {len(class_names)} كلاس")
    st.caption("💡 للنتيجة الأدق: صورة لورقة واحدة، إضاءة طبيعية، وخلفية بسيطة.")

uploaded = st.file_uploader("📤 ارفع صورة النبات", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.markdown(
        '<div class="card empty"><div class="icon">🍃</div>'
        "<h4>مفيش صورة لسه</h4>"
        "<p>اختار صورة ورقة نبات واضحة وبإضاءة كويسة علشان النتيجة تبقى أدق.</p></div>",
        unsafe_allow_html=True,
    )
    st.stop()

file_bytes = uploaded.getvalue()
image = Image.open(io.BytesIO(file_bytes))

with st.spinner("جاري التحليل..."):
    probs = predict(model, file_bytes, DIVIDE_255)

top_idx = np.argsort(probs)[::-1][:show_top]
best = int(top_idx[0])
best_name = class_names[best]
conf = float(probs[best])

info = kb.get("classes", {}).get(best_name, {})
plant_info = kb.get("plants", {}).get(info.get("plant", ""), {})
plant_ar = plant_info.get("name_ar", info.get("plant", best_name))
disease_ar = info.get("disease_ar", "-")
healthy = "healthy" in best_name.lower()

# ---------------- الصورة + النتيجة ----------------
col_img, col_res = st.columns([1, 1], gap="large")

with col_img:
    st.image(image, caption="الصورة المرفوعة", width="stretch")

with col_res:
    if conf < 0.5:
        badge_cls, badge_txt = "unsure", "غير مؤكد ❓"
    elif healthy:
        badge_cls, badge_txt = "ok", "سليم ✅"
    else:
        badge_cls, badge_txt = "bad", "مصاب ⚠️"
    st.markdown(
        f'<div class="card result" style="--c:{conf_color(conf)}">'
        f'<span class="badge {badge_cls}">{badge_txt}</span>'
        '<div class="label" style="margin-top:14px">النبات</div>'
        f'<div class="value">{esc(plant_ar)}</div>'
        '<div class="label">الحالة / المرض</div>'
        f'<div class="value">{esc(disease_ar)}</div>'
        f'<div class="row"><span>نسبة الثقة</span><b>{conf * 100:.1f}%</b></div>'
        f"{bar(conf)}"
        "</div>",
        unsafe_allow_html=True,
    )
    if conf < 0.6:
        st.warning("ثقة الموديل منخفضة. جرب صورة أوضح لورقة واحدة وإضاءة كويسة.")

# ---------------- التفاصيل ----------------
tab1, tab2, tab3, tab4 = st.tabs(["💊 العلاج", "🌱 عن النبات", "📊 كل التوقعات", "🔥 Grad-CAM"])

with tab1:
    render_recommendations(info, best_name, conf)

with tab2:
    if plant_info:
        st.markdown(
            '<div class="card"><h4>التربة</h4>'
            f'<p>{esc(plant_info.get("soil", "-"))}</p></div>'
            '<div class="card"><h4>الري</h4>'
            f'<p>{esc(plant_info.get("watering", "-"))}</p></div>',
            unsafe_allow_html=True,
        )
    else:
        st.info("مفيش معلومات عن النبات ده.")

with tab3:
    rows = ""
    for i in top_idx:
        p = float(probs[int(i)])
        rows += (
            f'<div class="row"><span>{esc(display_name(class_names[int(i)]))}</span>'
            f"<b>{p * 100:.1f}%</b></div>{bar(p)}"
        )
    st.markdown(f'<div class="card">{rows}</div>', unsafe_allow_html=True)

with tab4:
    if not show_cam:
        st.info("فعّل الخريطة الحرارية من السايد بار.")
    else:
        try:
            heat = compute_gradcam(model, preprocess(image, DIVIDE_255), best)
            overlay = overlay_heatmap(image, heat)
            c1, c2 = st.columns(2)
            c1.image(
                ImageOps.exif_transpose(image).convert("RGB").resize(IMG_SIZE),
                caption="الصورة الأصلية",
                width="stretch",
            )
            c2.image(overlay, caption="Grad-CAM", width="stretch")
            st.markdown(
                '<div class="card"><h4>إزاي تقرأ الخريطة؟</h4>'
                "<p>المناطق الحمرا والصفرا هي الأجزاء اللي الموديل ركّز عليها علشان يوصل للنتيجة، "
                "والمناطق الزرقا ملهاش تأثير. لو التركيز على البقع أو التلف في الورقة يبقى الموديل "
                "بيبص في المكان الصح. ولو التركيز على الخلفية أو حواف الصورة يبقى في مشكلة في الموديل "
                "أو الداتا.</p></div>",
                unsafe_allow_html=True,
            )
        except Exception as e:
            st.error("معرفتش أعمل الخريطة الحرارية للموديل ده.")
            st.caption(f"{type(e).__name__}: {e}")

st.markdown(
    '<div class="footer-note">النتائج استرشادية وبتعتمد على الذكاء الاصطناعي، '
    "ومش بديل لاستشارة مهندس زراعي مختص.</div>",
    unsafe_allow_html=True,
)