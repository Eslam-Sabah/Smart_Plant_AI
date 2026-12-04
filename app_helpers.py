"""Helpers for app.py (Streamlit): input validation, schema check and a Grad-CAM that
matches the one used in gradcam_xai.py.

Keep this file next to app.py.
"""
import io

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

MAX_BYTES = 10 * 1024 * 1024  # reject uploads larger than 10 MB
MIN_SIDE = 64                 # reject images smaller than 64 px on either side
MAX_SIDE = 1024               # larger images are shrunk (the model sees 224 px anyway)


def load_uploaded_image(raw):
    """Validate an uploaded file. Returns (rgb_image, clean_png_bytes, error_message).

    On any problem the image and bytes are None and error_message is a user-friendly text,
    so the app can show it instead of crashing.
    """
    if not raw:
        return None, None, "الملف فاضي. ارفع صورة تانية."
    if len(raw) > MAX_BYTES:
        return None, None, (
            f"الصورة كبيرة ({len(raw) / 1024 / 1024:.1f} MB). "
            f"الحد الأقصى {MAX_BYTES // 1024 // 1024} MB."
        )
    try:
        Image.open(io.BytesIO(raw)).verify()  # catches truncated / fake files
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception:
        return None, None, (
            "معرفتش أقرأ الملف كصورة. الملف ممكن يكون تالف أو مش صورة حقيقية. "
            "جرّب صورة تانية (JPG أو PNG)."
        )

    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white, rgba).convert("RGB")  # transparent -> white, not black
    else:
        img = img.convert("RGB")

    w, h = img.size
    if min(w, h) < MIN_SIDE:
        return None, None, (
            f"الصورة صغيرة جدًا ({w}x{h}). استخدم صورة أبعادها {MIN_SIDE} بكسل على الأقل."
        )

    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return img, buf.getvalue(), None


def leaf_like_ratio(img):
    """Share of pixels with plant-like colours (green / yellow / brown, not grey or blue).

    A rough heuristic to flag photos that are probably not a plant leaf. It can be wrong
    (e.g. a green object) and is only used for a soft warning.
    """
    small = img.convert("RGB").resize((96, 96))
    hsv = np.asarray(small.convert("HSV"), dtype=np.float32)
    hue = hsv[..., 0] * 360.0 / 255.0
    sat = hsv[..., 1] / 255.0
    val = hsv[..., 2] / 255.0
    mask = (hue >= 20) & (hue <= 170) & (sat >= 0.15) & (val >= 0.15)
    return float(mask.mean())


def check_schema(model, class_names, img_size):
    """Return a list of problems between the loaded model and the app's expectations."""
    problems = []
    try:
        shape = tuple(model.input_shape)
        if shape[1:3] != tuple(img_size) or shape[-1] != 3:
            problems.append(f"الموديل متوقع إدخال بحجم {shape[1:]} والتطبيق بيبعت {tuple(img_size) + (3,)}.")
    except Exception:
        problems.append("معرفتش أقرأ شكل مدخلات الموديل.")
    try:
        n_out = int(model.output_shape[-1])
        if n_out != len(class_names):
            problems.append(
                f"الموديل بيطلّع {n_out} كلاس لكن class_names.json فيه {len(class_names)} كلاس."
            )
    except Exception:
        problems.append("معرفتش أقرأ شكل مخرجات الموديل.")
    return problems


def _is_feature_map(layer):
    try:
        return len(layer.output.shape) == 4
    except Exception:
        return False


def gradcam_logits(model, x, class_idx):
    """Grad-CAM for `class_idx` on the last convolutional map.

    - every layer is called with training=False (otherwise the random augmentation layers
      flip / rotate the image and the heatmap no longer matches the displayed photo);
    - the gradient is taken on the pre-softmax logit, so it does not vanish when the
      softmax is saturated (confidence close to 1).
    """
    last = model.layers[-1]
    if not isinstance(last, tf.keras.layers.Dense):
        raise RuntimeError("آخر طبقة في الموديل مش Dense، ومش قادر أحسب Grad-CAM.")

    nested = [l for l in model.layers if isinstance(l, tf.keras.Model)]
    if nested:
        base = max(nested, key=lambda l: len(l.layers))  # the backbone, not an augmentation block
        idx = model.layers.index(base)
        pre = [l for l in model.layers[:idx] if not isinstance(l, tf.keras.layers.InputLayer)]
        post = model.layers[idx + 1 : -1]
        conv = [l for l in base.layers if _is_feature_map(l)][-1]
        sub = tf.keras.Model(base.inputs, [conv.output, base.output])
    else:
        pre, post = [], []
        conv = [l for l in model.layers[:-1] if _is_feature_map(l)][-1]
        sub = tf.keras.Model(model.inputs, [conv.output, last.input])

    h = tf.convert_to_tensor(x, dtype=tf.float32)
    for l in pre:
        h = l(h, training=False)

    with tf.GradientTape() as tape:
        conv_out, y = sub(h, training=False)
        tape.watch(conv_out)
        for l in post:
            y = l(y, training=False)
        logits = tf.matmul(y, last.kernel) + last.bias
        score = logits[:, class_idx]

    grads = tape.gradient(score, conv_out)
    if grads is None:
        raise RuntimeError("مقدرتش أحسب الـ gradients لبنية الموديل ده")
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    heat = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights, axis=-1)).numpy()
    if heat.max() > 0:
        heat = heat / heat.max()
    return heat
