"""ai_layer.py - Gemini explanation layer with verified treatment sources.

Drop this file next to app.py. It adds two things:

1. A short, plain-language explanation of the model's prediction, written by
   Gemini from the photo and the model's own scores, in the language the user
   picked, and honest about uncertainty.
2. A list of verified treatment sources for the predicted class, with the link
   shown in the app. The treatment facts in the explanation come from those
   sources, not from the AI's own memory.

Every link in SOURCES was fetched on 8 December 2026 and read to confirm it
covers that specific disease (or, for the "healthy" classes, that crop's care).
Nothing in here is a homepage, a search page or a link we could not open.

The app works exactly as before when this file is missing, when no API key is
configured, or when the Gemini call fails: every failure comes back as
{"ok": False, "error": ...} and the caller shows a message.

Configuration (Streamlit secrets, .streamlit/secrets.toml locally or the
Secrets box on Streamlit Cloud):

    GEMINI_API_KEY = "..."              # required, from https://aistudio.google.com/apikey
    GEMINI_MODEL = "gemini-2.5-flash"   # optional, this is the default

Only `requests` is needed, and the project already pins it.
"""
from __future__ import annotations

import base64

import requests

ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_MODEL = "gemini-2.5-flash"
TIMEOUT = 30  # seconds
SOURCES_VERIFIED_ON = "8 December 2026"
SOURCES_VERIFIED_ON_AR = "8 ديسمبر 2026"

VERDICTS = ("confident", "uncertain", "probably_wrong")


# ------------------------------------------------------------------ settings
def _secrets():
    try:
        import streamlit as st

        return st.secrets
    except Exception:  # no streamlit, or no secrets.toml at all
        return {}


def setting(name, default=None):
    """Read a secret without ever raising: missing file, missing key, empty value."""
    try:
        value = _secrets()[name]
    except Exception:
        return default
    return value or default


def api_key():
    return setting("GEMINI_API_KEY")


def model_name():
    return setting("GEMINI_MODEL", DEFAULT_MODEL)


def is_configured():
    return bool(api_key())


# ------------------------------------------------------------------ sources
# One entry per class label in class_names.json. Each was opened and read on
# 2026-12-08; `quote` is a short verbatim fragment of the source's own wording,
# in English, which is what the explanation is allowed to translate from.
# scope: "generic" (advice that applies anywhere) or "egypt" (Egypt-specific).
SOURCES = {
    "Apple___Apple_scab": [
        {
            "org": "Washington State University Extension (Hortsense)",
            "title": "Apple: Apple scab",
            "url": "https://hortsense.cahnrs.wsu.edu/fact-sheet/apple-scab/",
            "scope": "generic",
            "quote": "Plant scab-resistant varieties such as 'Akane', 'Chehalis', 'Liberty', 'Paulared', 'Prima', or 'Tydeman Red'. Apply fungicides when leaves are separating, just exposing bud cluster.",
        }
    ],
    "Apple___Black_rot": [
        {
            "org": "Penn State Extension",
            "title": "Pome Fruit Disease - Black Rot and Frogeye Leaf Spot",
            "url": "https://extension.psu.edu/pome-fruit-disease-black-rot-and-frogeye-leaf-spot",
            "scope": "generic",
            "quote": "Prune out cankers, dead branches, twigs, etc., which serve as inoculum sources and dispose of dead wood. Captan and fungicides containing a strobilurin are effective in controlling black rot on fruit.",
        }
    ],
    "Apple___Cedar_apple_rust": [
        {
            "org": "Clemson University Home & Garden Information Center",
            "title": "Cedar-Apple Rust",
            "url": "https://hgic.clemson.edu/factsheet/cedar-apple-rust/",
            "scope": "generic",
            "quote": "Pruning of infected branches and leaves on apple and crabapple trees can help to slow the spread of the infection. Fungicides will only be effective if they are sprayed before leaves become infected.",
        }
    ],
    "Apple___healthy": [
        {
            "org": "University of Minnesota Extension",
            "title": "Growing apples in the home garden",
            "url": "https://extension.umn.edu/garden-and-home/yard-and-garden/gardening-in-minnesota/growing-apples",
            "scope": "generic",
            "quote": "Apple trees need at least 8 hours of sun per day during the growing season. Some varieties are more resistant to disease damage than others.",
        }
    ],
    "Blueberry___healthy": [
        {
            "org": "University of Maryland Extension",
            "title": "Growing Blueberries in a Home Garden",
            "url": "https://extension.umd.edu/resource/growing-blueberries-home-garden",
            "scope": "generic",
            "quote": "Blueberry is an acid-loving plant requiring a soil pH in the 4.5-5.5 range. In most cases, sulfur will need to be incorporated into the soil prior to planting.",
        }
    ],
    "Cherry_(including_sour)___Powdery_mildew": [
        {
            "org": "Washington State University Tree Fruit",
            "title": "Cherry powdery mildew",
            "url": "https://treefruit.wsu.edu/disease-management/cherry-powdery-mildew/",
            "scope": "generic",
            "quote": "Manage irrigation. In the arid west in a typical dry spring, early irrigation may stimulate early cherry powdery mildew infections.",
        }
    ],
    "Cherry_(including_sour)___healthy": [
        {
            "org": "Iowa State University Extension",
            "title": "Growing cherries in the home garden",
            "url": "https://yardandgarden.extension.iastate.edu/how-to/growing-cherries-home-garden",
            "scope": "generic",
            "quote": "Cherries perform best in moist, well-drained, fertile soils. Avoid wet, poorly drained sites. Trees should also receive full sun.",
        }
    ],
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": [
        {
            "org": "Cornell University, College of Agriculture and Life Sciences",
            "title": "Gray leaf spot of corn",
            "url": "https://cals.cornell.edu/field-crops/corn/diseases-of-corn/gray-leaf-spot",
            "scope": "generic",
            "quote": "Management strategies for gray leaf spot include tillage, crop rotation and planting resistant hybrids. Fungicides may be needed to prevent significant loss when plants are infected early.",
        }
    ],
    "Corn_(maize)___Common_rust_": [
        {
            "org": "University of California IPM",
            "title": "Corn: Common rust",
            "url": "https://ipm.ucanr.edu/agriculture/corn/common-rust/",
            "scope": "generic",
            "quote": "Use resistant hybrids to prevent common rust. Generally, fungicides are not required under California conditions.",
        }
    ],
    "Corn_(maize)___Northern_Leaf_Blight": [
        {
            "org": "University of Minnesota Extension",
            "title": "Northern corn leaf blight",
            "url": "https://extension.umn.edu/agriculture/crop-production/corn/northern-corn-leaf-blight",
            "scope": "generic",
            "quote": "Use resistant hybrids. Crop rotation and tillage practices may be helpful in some cases.",
        }
    ],
    "Corn_(maize)___healthy": [
        {
            "org": "University of Minnesota Extension",
            "title": "Growing sweet corn",
            "url": "https://extension.umn.edu/garden-and-home/yard-and-garden/gardening-in-minnesota/growing-sweet-corn",
            "scope": "generic",
            "quote": "Sweet corn grows best in well-drained soil supplied with organic matter, with a pH of 5.8 to 7.0.",
        }
    ],
    "Grape___Black_rot": [
        {
            "org": "Oklahoma State University Extension",
            "title": "Black Rot of Grapes",
            "url": "https://extension.okstate.edu/fact-sheets/black-rot-of-grapes",
            "scope": "generic",
            "quote": "Removing mummies from the vineyard is helpful to prevent the spread of fungal spores. Certain fungicides are effective for preventing black rot if they are applied beginning early in the spring.",
        }
    ],
    "Grape___Esca_(Black_Measles)": [
        {
            "org": "University of California IPM",
            "title": "Grape: Esca (Black Measles)",
            "url": "https://ipm.ucanr.edu/agriculture/grape/esca-black-measles/",
            "scope": "generic",
            "quote": "After a pruning wound is infected, the pathogen establishes a permanent, localized wood infection, which cannot be eradicated by fungicide applications.",
        }
    ],
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": [
        {
            "org": "University of Kentucky, Scouting Guide for Problems of Fruit",
            "title": "Leaf Spots of Grapes",
            "url": "https://fruitscout.mgcafe.uky.edu/leaf-spots-grapes",
            "scope": "generic",
            "quote": "Increase air circulation to encourage drying of plant tissues (pruning, thinning, spacing, and managing weeds). Apply fungicides, especially early season fungicides used to control primary diseases.",
        }
    ],
    "Grape___healthy": [
        {
            "org": "Oklahoma State University Extension",
            "title": "Growing Grapes in the Home Garden",
            "url": "https://extension.okstate.edu/fact-sheets/growing-grapes-in-the-home-garden-2",
            "scope": "generic",
            "quote": "If it doesn't rain enough to adequately water the vines during any two weeks of the growing season, water should be applied to wet the soil to a depth of 12 inches.",
        }
    ],
    "Orange___Haunglongbing_(Citrus_greening)": [
        {
            "org": "University of California IPM",
            "title": "Citrus: Huanglongbing",
            "url": "https://ipm.ucanr.edu/agriculture/citrus/huanglongbing/",
            "scope": "generic",
            "quote": "Maintaining trees in good health, especially root health, is important for trees to withstand huanglongbing. There is no cure for the disease.",
        }
    ],
    "Peach___Bacterial_spot": [
        {
            "org": "Penn State Extension",
            "title": "Stone Fruit Disease - Bacterial Spot",
            "url": "https://extension.psu.edu/stone-fruit-disease-bacterial-spot/",
            "scope": "generic",
            "quote": "Chemical sprays with copper-based bactericide and the antibiotic oxytetracycline have moderate efficacy but must be used preventatively. Trees in poor vigor are more susceptible, so orchard management programs should be designed to maintain good vigor.",
        }
    ],
    "Peach___healthy": [
        {
            "org": "Clemson University Home & Garden Information Center",
            "title": "Peaches & Nectarines",
            "url": "https://hgic.clemson.edu/factsheet/peaches-nectarines/",
            "scope": "generic",
            "quote": "Pick an area where the trees will be in the sun most or all of the day. The early morning sun is particularly important because it dries the dew from trees.",
        }
    ],
    "Pepper,_bell___Bacterial_spot": [
        {
            "org": "University of California IPM",
            "title": "Peppers: Bacterial spot",
            "url": "https://ipm.ucanr.edu/agriculture/peppers/bacterial-spot/",
            "scope": "generic",
            "quote": "Use indexed pathogen-negative seed, treated seed, or disease-free transplants. Rotate out of peppers for at least 1 year. Use furrow or drip irrigation instead of overhead irrigation.",
        }
    ],
    "Pepper,_bell___healthy": [
        {
            "org": "University of Minnesota Extension",
            "title": "Growing peppers",
            "url": "https://extension.umn.edu/garden-and-home/yard-and-garden/gardening-in-minnesota/growing-peppers",
            "scope": "generic",
            "quote": "Use black plastic mulch to warm the soil, decrease weed growth and keep soil moisture.",
        }
    ],
    "Potato___Early_blight": [
        {
            "org": "University of California IPM",
            "title": "Potato: Early blight",
            "url": "https://ipm.ucanr.edu/agriculture/potato/early-blight/",
            "scope": "generic",
            "quote": "Early blight can be minimized by maintaining optimum growing conditions, including proper fertilization, irrigation, and management of other pests.",
        }
    ],
    "Potato___Late_blight": [
        {
            "org": "Penn State Extension",
            "title": "Tomato and Potato Late Blight in the Home Garden",
            "url": "https://extension.psu.edu/tomato-potato-late-blight-in-the-home-garden",
            "scope": "generic",
            "quote": "Examine your tomato plants daily. You are more likely to save plants in a garden when only a few foliar symptoms are initially observed.",
        }
    ],
    "Potato___healthy": [
        {
            "org": "University of Minnesota Extension",
            "title": "Growing potatoes",
            "url": "https://extension.umn.edu/garden-and-home/yard-and-garden/gardening-in-minnesota/growing-potatoes",
            "scope": "generic",
            "quote": "Do not plant potatoes purchased at the grocery store, as the store may treat them with chemicals to keep tubers dormant. Diseases may also infect the potatoes.",
        }
    ],
    "Raspberry___healthy": [
        {
            "org": "University of Illinois Extension",
            "title": "Growing raspberries",
            "url": "https://extension.illinois.edu/small-fruits/growing-raspberries",
            "scope": "generic",
            "quote": "Plant in early spring at the same depth they were in field/nursery. Spread roots laterally and water immediately after transplanting.",
        }
    ],
    "Soybean___healthy": [
        {
            "org": "NC State Extension",
            "title": "North Carolina Soybean Production Guide - Soybean planting decisions",
            "url": "https://content.ces.ncsu.edu/north-carolina-soybean-production-guide/soybean-planting-decisions",
            "scope": "generic",
            "quote": "Planting date is one of the most important agronomic decisions affecting soybean yield, with earlier planting dates typically resulting in more main stem nodes and subsequently higher yields.",
        }
    ],
    "Squash___Powdery_mildew": [
        {
            "org": "Cornell University, Vegetable Program",
            "title": "Cucurbit powdery mildew",
            "url": "https://www.vegetables.cornell.edu/pest-management/disease-factsheets/cucurbit-powdery-mildew/",
            "scope": "generic",
            "quote": "Cultural and biological controls including resistant varieties. Although all cucurbits are susceptible, symptoms are less common on cucumber and melon because many commercial cultivars have resistance.",
        }
    ],
    "Strawberry___Leaf_scorch": [
        {
            "org": "NC State Extension",
            "title": "Leaf Scorch of Strawberry",
            "url": "https://content.ces.ncsu.edu/leaf-scorch-of-strawberry",
            "scope": "generic",
            "quote": "Select a planting site with good air drainage and sun exposure. Cultivars resistant to leaf scorch may be available and need to be evaluated for specific horticultural characteristics.",
        }
    ],
    "Strawberry___healthy": [
        {
            "org": "University of Illinois Extension",
            "title": "Growing strawberries",
            "url": "https://extension.illinois.edu/small-fruits/growing-strawberries",
            "scope": "generic",
            "quote": "Strawberries should be planted as soon as the ground can be prepared in the spring. Do not plant if the soil is wet.",
        }
    ],
    "Tomato___Bacterial_spot": [
        {
            "org": "University of California IPM",
            "title": "Tomato: Bacterial spot",
            "url": "https://ipm.ucanr.edu/agriculture/tomato/bacterial-spot/",
            "scope": "generic",
            "quote": "Cultural practices and preventive sprays of copper help to manage bacterial spot.",
        }
    ],
    "Tomato___Early_blight": [
        {
            "org": "University of Maryland Extension",
            "title": "Early Blight of Tomatoes",
            "url": "https://extension.umd.edu/resource/early-blight-tomatoes",
            "scope": "generic",
            "quote": "Provide adequate spacing to increase air circulation and remove all suckers that emerge from the plant base.",
        }
    ],
    "Tomato___Late_blight": [
        {
            "org": "Penn State Extension",
            "title": "Tomato and Potato Late Blight in the Home Garden",
            "url": "https://extension.psu.edu/tomato-potato-late-blight-in-the-home-garden",
            "scope": "generic",
            "quote": "Examine your tomato plants daily. You are more likely to save plants in a garden when only a few foliar symptoms are initially observed.",
        }
    ],
    "Tomato___Leaf_Mold": [
        {
            "org": "Utah State University Extension",
            "title": "Tomato, Pepper, Eggplant: Leaf Mold",
            "url": "https://extension.usu.edu/vegetableguide/tomato-pepper-eggplant/leaf-mold",
            "scope": "generic",
            "quote": "Remove all crop residue at the end of the season.",
        }
    ],
    "Tomato___Septoria_leaf_spot": [
        {
            "org": "University of Maryland Extension",
            "title": "Septoria Leaf Spot of Tomatoes",
            "url": "https://extension.umd.edu/resource/septoria-leaf-spot-tomatoes",
            "scope": "generic",
            "quote": "Provide adequate spacing to increase air circulation and remove all suckers that emerge from the plant base. Keep plants well mulched to minimize soil splashing.",
        }
    ],
    "Tomato___Spider_mites Two-spotted_spider_mite": [
        {
            "org": "University of Connecticut IPM",
            "title": "Tomato - Spider Mites",
            "url": "https://ipm.cahnr.uconn.edu/tomato-spider-mites/",
            "scope": "generic",
            "quote": "Encourage natural enemies like lady beetles, lacewings, and predatory thrips. Physically spraying plants with high pressure water can help to dislodge the mites and reduce the populations.",
        }
    ],
    "Tomato___Target_Spot": [
        {
            "org": "Mississippi State University Extension",
            "title": "Tomato Diseases and Disorders (P3175)",
            "url": "https://cto.extension.msstate.edu/sites/default/files/publications/P3175_web.pdf",
            "scope": "generic",
            "quote": "Target spot can be a severe problem in both the field and greenhouse. Long periods of high moisture and moderate temperatures favor disease development.",
        }
    ],
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": [
        {
            "org": "University of California IPM",
            "title": "Tomato: Tomato yellow leaf curl",
            "url": "https://ipm.ucanr.edu/agriculture/tomato/tomato-yellow-leaf-curl/",
            "scope": "generic",
            "quote": "Select TYLCV-resistant varieties. Use virus- and whitefly-free transplants. Cover plants with floating row covers of fine mesh to protect from whitefly infestations.",
        }
    ],
    "Tomato___Tomato_mosaic_virus": [
        {
            "org": "Washington State University Extension (Hortsense)",
            "title": "Tomato: Mosaic viruses",
            "url": "https://hortsense.cahnrs.wsu.edu/fact-sheet/tomato-mosaic-viruses/",
            "scope": "generic",
            "quote": "Control weeds in and around the garden to reduce numbers of possible hosts. Plant resistant varieties.",
        }
    ],
    "Tomato___healthy": [
        {
            "org": "University of Minnesota Extension",
            "title": "Growing tomatoes",
            "url": "https://extension.umn.edu/garden-and-home/yard-and-garden/gardening-in-minnesota/growing-tomatoes",
            "scope": "generic",
            "quote": "Transplant outdoors after all danger of frost has passed and the soil has warmed.",
        }
    ],
}


def sources_for(class_label):
    """Verified sources for one class label, or [] when we have none."""
    return SOURCES.get(class_label, [])


# ------------------------------------------------------------ model numbers
def reliability(top_probs, leaf_ratio=None, low=0.60, margin=0.25, leaf_min=0.15):
    """Read the model's own numbers, with no AI involved.

    These flags are what make the app honest even if the AI says something
    over-confident, so the caller shows them on their own as well.
    """
    probs = [float(p) for p in top_probs]
    top = probs[0] if probs else 0.0
    second = probs[1] if len(probs) > 1 else 0.0
    flags = []
    if leaf_ratio is not None and leaf_ratio < leaf_min:
        flags.append("probably_not_a_leaf")
    if top < low:
        flags.append("low_confidence")
    if top - second < margin:
        flags.append("close_call")
    return {
        "top": top,
        "second": second,
        "margin": top - second,
        "leaf_ratio": leaf_ratio,
        "flags": flags,
    }


# ------------------------------------------------------------------- prompt
def _flag_words(rel):
    out = []
    if "probably_not_a_leaf" in rel["flags"]:
        out.append(
            "the photo has very few plant-coloured pixels, so it may not show a leaf at all"
        )
    if "low_confidence" in rel["flags"]:
        out.append("the top score is below 60%, which is low for this model")
    if "close_call" in rel["flags"]:
        out.append("the second class is within 25 points of the first, so two answers are close")
    return out


def build_prompt(lang, prediction, top_pairs, rel, source_text=""):
    lines = [
        "You are the explanation layer of a plant-disease web app. A user uploaded one photo.",
        "A small image classifier has already run. You explain its result to the user in plain language.",
        "",
        "The classifier: EfficientNetB0 trained on PlantVillage (38 classes, 14 crops). It was trained on",
        "laboratory photos of single leaves on plain backgrounds, so it is weaker on field photos,",
        "cluttered backgrounds, other crops, and diseases it was never trained on.",
        "",
        f"Predicted class: {prediction}",
        "Model scores (these are raw softmax scores, not calibrated probabilities):",
    ]
    for name, p in top_pairs:
        lines.append(f"  - {name}: {p * 100:.1f}%")
    if rel.get("leaf_ratio") is not None:
        lines.append(f"Plant-coloured pixel share in the photo: {rel['leaf_ratio'] * 100:.0f}%")
    words = _flag_words(rel)
    lines.append(
        "Automatic checks on the numbers: " + ("; ".join(words) if words else "nothing flagged")
    )
    if source_text.strip():
        lines += [
            "",
            "The app shows the user the link to this source, and quotes it. These are the source's own",
            "words (English). Translate their meaning; they are the ONLY source of treatment facts you",
            "may use:",
            source_text.strip(),
        ]
    else:
        lines += [
            "",
            "No verified source is available for this class. Then give no treatment specifics at all:",
            "say that the app has no verified source for this class and that the user should ask their",
            "local extension service or agronomist.",
        ]
    lines += [
        "",
        "What to write:",
        "- Look at the photo yourself and compare it with the predicted class. If the photo does not",
        "  show that plant or that kind of damage, or is not a leaf at all, say so plainly.",
        "- Say clearly how much the result can be trusted, using the automatic checks above.",
        "- Recommend the treatment that the source above describes, in your own words, and say it comes",
        "  from that source by name. Do not add any treatment that is not in it.",
        "- Never give a dose, a concentration, a spray interval, or a product name that is not in the",
        "  source. Say that the label on the product is what governs the dose, and that the choice of a",
        "  registered product should come from the local extension service or the ministry of agriculture.",
        "- 110 to 170 words. Plain sentences. At most three short bullet points, no headings,",
        "  no tables, no markdown bold, no emoji, no URLs (the app prints the link itself).",
    ]
    if lang == "ar":
        lines += [
            "",
            "Language: write in Egyptian colloquial Arabic (العامية المصرية), the way a helpful",
            "agronomist would talk to a farmer. Keep plant and disease names clear, and do not use",
            "formal fusHa unless a term has no common Egyptian word. Keep the source's organisation",
            "name in English so the user can match it with the link.",
        ]
    else:
        lines += ["", "Language: write in clear, simple English."]
    lines += [
        "",
        "Format, exactly:",
        "VERDICT: confident | uncertain | probably_wrong",
        "TEXT:",
        "<the explanation>",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------- api calls
def _api_message(response):
    try:
        err = response.json().get("error", {})
        return str(err.get("message", ""))[:300]
    except Exception:
        return (response.text or "")[:300]


def _extract_text(data):
    try:
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip()
    except Exception:
        return ""


def _parse(text):
    """Split 'VERDICT: x / TEXT: y'. Tolerates a model that ignores the format."""
    verdict = None
    body = text.strip()
    lines = body.splitlines()
    if lines and lines[0].upper().startswith("VERDICT"):
        raw = lines[0].split(":", 1)[-1].strip().lower().replace(" ", "_").replace("-", "_")
        if raw in VERDICTS:
            verdict = raw
        lines = lines[1:]
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and lines[0].upper().startswith("TEXT"):
        lines = lines[1:]
    body = "\n".join(lines).strip()
    return verdict, body


def explain(image_bytes, mime, lang, prediction, top_pairs, rel, source_text=""):
    """Ask Gemini for the explanation. Never raises.

    Returns {"ok": True, "verdict", "text", "model"} or {"ok": False, "error"}.
    """
    key = api_key()
    if not key:
        return {"ok": False, "error": "no_key"}

    prompt = build_prompt(lang, prediction, top_pairs, rel, source_text)
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": mime or "image/png",
                            "data": base64.b64encode(image_bytes).decode("ascii"),
                        }
                    },
                ],
            }
        ],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 900},
    }
    model = model_name()
    try:
        response = requests.post(
            ENDPOINT.format(model=model),
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
            json=payload,
            timeout=TIMEOUT,
        )
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}

    if response.status_code != 200:
        return {"ok": False, "error": f"HTTP {response.status_code}: {_api_message(response)}"}

    text = _extract_text(response.json())
    if not text:
        return {"ok": False, "error": "the model returned no text (blocked or empty)"}

    verdict, body = _parse(text)
    if verdict is None:
        verdict = "uncertain"
    # The numbers win: an AI may not call it confident when the model's own
    # scores are weak.
    if rel["flags"] and verdict == "confident":
        verdict = "uncertain"
    return {"ok": True, "verdict": verdict, "text": body, "model": model}
