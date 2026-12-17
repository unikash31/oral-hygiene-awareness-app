import base64
from pathlib import Path
import streamlit as st

from predictor import predict_image
from tips import DISCLAIMER, get_tips_for_label

BASE_DIR = Path(__file__).resolve().parent
BG_IMAGE_PATH = BASE_DIR / "assets" / "dental-bg.jpg"
MODEL_PATH = BASE_DIR / "models" / "efficientnet_b0_oral.onnx"
META_PATH = BASE_DIR / "models" / "model_meta.json"

st.set_page_config(
    page_title="Oral Hygiene Awareness Helper",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def get_base64_image(image_path: Path) -> str | None:
    if not image_path.exists():
        return None
    return base64.b64encode(image_path.read_bytes()).decode("utf-8")


def normalize_prediction(raw_result: dict) -> dict:
    label = str(raw_result.get("predicted_class") or raw_result.get("label") or "Unknown")

    if "confidence_percent" in raw_result:
        confidence = float(raw_result["confidence_percent"]) / 100.0
    elif "confidence" in raw_result:
        conf_val = float(raw_result["confidence"])
        confidence = conf_val / 100.0 if conf_val > 1.0 else conf_val
    else:
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    scores: dict[str, float] = {}
    ranked = raw_result.get("ranked_predictions")
    if isinstance(ranked, list):
        for item in ranked:
            if isinstance(item, dict) and "label" in item:
                if "probability" in item:
                    prob = float(item["probability"])
                elif "confidence" in item:
                    val = float(item["confidence"])
                    prob = val / 100.0 if val > 1.0 else val
                else:
                    prob = 0.0
                scores[str(item["label"])] = max(0.0, min(1.0, prob))
    elif isinstance(raw_result.get("scores"), dict):
        for cls_name, val in raw_result["scores"].items():
            prob = float(val)
            if prob > 1.0:
                prob = prob / 100.0
            scores[str(cls_name)] = max(0.0, min(1.0, prob))

    low_confidence = bool(raw_result.get("low_confidence", confidence < 0.60))
    low_confidence_note = raw_result.get("low_confidence_note") or (
        "Confidence is relatively low. Lighting, blur, framing, or image angle may affect "
        "accuracy—treat this output cautiously and consult a dentist for any concern."
        if low_confidence
        else None
    )

    tips = raw_result.get("preventive_tips")
    if not tips:
        try:
            tips = get_tips_for_label(label)
        except Exception:
            tips = None

    return {
        "label": label,
        "confidence": confidence,
        "scores": scores,
        "low_confidence": low_confidence,
        "low_confidence_note": low_confidence_note,
        "tips": tips,
        "disclaimer": raw_result.get("disclaimer") or DISCLAIMER,
    }


def normalize_tips(tips_data) -> list[str]:
    if isinstance(tips_data, list):
        cleaned = [str(item).strip() for item in tips_data if str(item).strip()]
        if cleaned:
            return cleaned
    elif isinstance(tips_data, str) and tips_data.strip():
        cleaned = [line.strip("- •").strip() for line in tips_data.splitlines() if line.strip()]
        if cleaned:
            return cleaned

    return [
        "Brush twice daily for two minutes with a soft-bristled brush and fluoride toothpaste.",
        "Clean between teeth once a day using floss or interdental brushes.",
        "Rinse with plain water after meals or acidic/sugary drinks and keep regular dental checkups.",
    ]


bg_b64 = get_base64_image(BG_IMAGE_PATH)
if BG_IMAGE_PATH.exists():
    bg_css = f"""
    .stApp {{
        background-color: #f2f6fa;
        background-image: linear-gradient(rgba(255, 255, 255, 0.78), rgba(255, 255, 255, 0.78)),
                          url("/app/assets/dental-bg.jpg"),
                          linear-gradient(rgba(255, 255, 255, 0.78), rgba(255, 255, 255, 0.78)),
                          url("data:image/jpeg;base64,{bg_b64}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    """
else:
    bg_css = """
    .stApp {
        background-color: #f4f7fb;
    }
    """

st.markdown(
    f"""
    <style>
        {bg_css}

        /* Keep Streamlit top header clean and non-overlapping */
        [data-testid="stHeader"] {{
            background-color: rgba(255, 255, 255, 0.85) !important;
            backdrop-filter: blur(6px);
        }}

        .block-container {{
            max-width: 1120px;
            padding-top: 5.25rem !important;
            padding-bottom: 2.5rem;
        }}

        .hero-banner {{
            background: linear-gradient(90deg, #0d6e6e 0%, #1665b8 55%, #4638c7 100%);
            border-radius: 18px;
            padding: 1.5rem 1.75rem;
            margin-top: 0.25rem !important;
            margin-bottom: 1rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
        }}

        .hero-banner h1,
        .hero-banner p,
        .hero-banner div,
        .hero-banner span {{
            color: #ffffff !important;
            margin: 0;
        }}

        .hero-banner h1 {{
            font-size: 2rem;
            font-weight: 700;
            line-height: 1.2;
            margin-bottom: 0.45rem;
        }}

        .hero-banner p {{
            font-size: 1rem;
            opacity: 0.96;
        }}

        .disclaimer-box {{
            background-color: rgba(224, 238, 252, 0.96);
            border: 1px solid #bfd8f5;
            border-radius: 14px;
            padding: 0.9rem 1.15rem;
            margin-bottom: 1.35rem;
            color: #102a43 !important;
            font-size: 0.95rem;
            line-height: 1.45;
        }}

        .disclaimer-box *,
        .disclaimer-box strong {{
            color: #102a43 !important;
        }}

        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: rgba(255, 255, 255, 0.95) !important;
            border: 1px solid rgba(15, 23, 42, 0.14) !important;
            border-radius: 16px !important;
            padding: 0.5rem 0.75rem !important;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.06) !important;
        }}

        .stApp h1,
        .stApp h2,
        .stApp h3,
        .stApp h4,
        .stApp p,
        .stApp label,
        .stApp li,
        .stApp .stMarkdown,
        .stApp [data-testid="stCaptionContainer"],
        .stApp [data-testid="stWidgetLabel"] * {{
            color: #111111 !important;
        }}

        [data-testid="stFileUploaderDropzone"] {{
            background-color: #f4f6f9 !important;
            border: 1px dashed #9aa5b1 !important;
            border-radius: 12px !important;
            color: #111111 !important;
        }}

        [data-testid="stFileUploaderDropzone"] *,
        [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stFileUploaderDropzone"] span {{
            color: #111111 !important;
        }}

        [data-testid="stFileUploaderDropzone"] button,
        .stButton > button {{
            background-color: #ffffff !important;
            color: #111111 !important;
            border: 1px solid #cbd2d9 !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
        }}

        .stButton > button:hover:not(:disabled) {{
            background-color: #eef2f6 !important;
            border-color: #7b8794 !important;
            color: #111111 !important;
        }}

        .stButton > button:disabled {{
            background-color: rgba(255, 255, 255, 0.85) !important;
            color: #616e7c !important;
            border-color: #d9e2ec !important;
            opacity: 1 !important;
        }}

        [data-testid="stAlert"] {{
            background-color: #fff8e6 !important;
            border: 1px solid #f0c969 !important;
            border-radius: 12px !important;
        }}

        [data-testid="stAlert"] * {{
            color: #111111 !important;
        }}

        @media (max-width: 768px) {{
            .block-container {{
                padding-top: 4.75rem !important;
                padding-left: 0.75rem;
                padding-right: 0.75rem;
            }}

            .hero-banner {{
                padding: 1.15rem 1.2rem;
                border-radius: 14px;
            }}

            .hero-banner h1 {{
                font-size: 1.5rem;
            }}
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-banner">
        <h1>🦷 Oral Hygiene Awareness Helper</h1>
        <p>Upload a clear oral image to view an educational model prediction, confidence score, and general preventive hygiene habits.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="disclaimer-box">
        <strong>Disclaimer:</strong> {DISCLAIMER}
    </div>
    """,
    unsafe_allow_html=True,
)

left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    with st.container(border=True):
        st.subheader("1. Upload Image")
        uploaded_file = st.file_uploader(
            "Choose a JPG, PNG, or WEBP image",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="visible",
        )

        if uploaded_file is not None:
            st.image(uploaded_file, caption="Uploaded preview", use_container_width=True)

        analyze_clicked = st.button(
            "Analyze Image",
            disabled=(uploaded_file is None),
            use_container_width=True,
        )

with right_col:
    with st.container(border=True):
        st.subheader("2. Prediction & Hygiene Tips")

        if uploaded_file is None:
            st.write("Upload an image on the left and click **Analyze Image** to see results.")
        elif not analyze_clicked and (
            "last_prediction" not in st.session_state
            or st.session_state["last_prediction"].get("file_name") != uploaded_file.name
        ):
            st.write("Image ready. Click **Analyze Image** to run inference.")

        if analyze_clicked and uploaded_file is not None:
            try:
                raw_bytes = uploaded_file.getvalue()
                raw_result = predict_image(
                    raw_bytes,
                    model_path=MODEL_PATH,
                    meta_path=META_PATH,
                )
                normalized = normalize_prediction(raw_result)
                normalized["file_name"] = uploaded_file.name
                st.session_state["last_prediction"] = normalized
            except Exception as exc:
                st.error(f"Could not analyze image: {exc}")

        pred_data = st.session_state.get("last_prediction")
        if (
            pred_data is not None
            and uploaded_file is not None
            and pred_data.get("file_name") == uploaded_file.name
        ):
            label = pred_data["label"]
            confidence = pred_data["confidence"]
            scores = pred_data["scores"]

            st.markdown(f"**Top Category:** {label}")
            st.markdown(f"**Confidence Score:** {confidence * 100:.1f}%")
            st.progress(confidence)

            if pred_data["low_confidence"]:
                st.warning(pred_data["low_confidence_note"])

            if scores:
                st.markdown("**Class Confidence Breakdown**")
                for cls_name, pct in sorted(scores.items(), key=lambda item: item[1], reverse=True):
                    st.caption(f"{cls_name}: {pct * 100:.1f}%")
                    st.progress(pct)

            st.markdown("**General Preventive Hygiene Tips**")
            for tip in normalize_tips(pred_data["tips"]):
                st.markdown(f"- {tip}")