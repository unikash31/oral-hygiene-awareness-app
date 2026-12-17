import base64
import io
from pathlib import Path

from PIL import Image, ImageOps
import streamlit as st

from predictor import DentalClassifier, META_PATH, ONNX_PATH

BASE_DIR = Path(__file__).resolve().parent
BG_IMAGE_PATH = BASE_DIR / "assets" / "dental-bg.png"

st.set_page_config(
    page_title="Oral Hygiene Awareness Helper",
    page_icon="🦷",
    layout="wide",
)


def get_base64_image(img_path: Path) -> str | None:
    if not img_path.exists():
        return None
    return base64.b64encode(img_path.read_bytes()).decode("utf-8")


bg_b64 = get_base64_image(BG_IMAGE_PATH)
if bg_b64:
    bg_css = f"""
      .stApp {{
        background-image:
          linear-gradient(160deg, rgba(240, 253, 250, 0.84) 0%, rgba(239, 246, 255, 0.86) 100%),
          url("data:image/jpeg;base64,{bg_b64}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
      }}
    """
else:
    bg_css = """
      .stApp {
        background: linear-gradient(160deg, #f0fdfa 0%, #f8fafc 45%, #eff6ff 100%);
      }
    """

st.markdown(
    f"""
    <style>
      /* Make top header transparent and tighten top spacing */
      header[data-testid="stHeader"] {{
        background: transparent !important;
        height: 2.5rem;
      }}

      .block-container {{
        padding-top: 1.2rem !important;
        padding-bottom: 2.5rem;
        max-width: 1080px;
      }}

      {bg_css}

      /* Colorful hero header banner */
      .hero-banner {{
        background: linear-gradient(120deg, #0f766e 0%, #0284c7 55%, #4f46e5 100%);
        color: #ffffff;
        padding: 1.4rem 1.7rem;
        border-radius: 16px;
        margin-bottom: 1rem;
        box-shadow: 0 10px 25px -10px rgba(15, 118, 110, 0.45);
      }}

      .hero-banner h1 {{
        margin: 0 0 0.3rem 0;
        font-size: 1.8rem;
        font-weight: 700;
        color: #ffffff;
      }}

      .hero-banner p {{
        margin: 0;
        font-size: 0.96rem;
        color: rgba(255, 255, 255, 0.94);
      }}

      /* Slightly translucent cards so background shows softly around/behind */
      div[data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: rgba(255, 255, 255, 0.92) !important;
        backdrop-filter: blur(6px);
        border-radius: 14px !important;
      }}

      /* Category pill badge */
      .category-pill {{
        display: inline-block;
        background: linear-gradient(90deg, #ccfbf1, #e0f2fe);
        color: #0f766e;
        border: 1px solid #5eead4;
        font-weight: 700;
        font-size: 1.05rem;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        margin-bottom: 0.65rem;
      }}

      /* Styled preventive tip cards */
      .tip-item {{
        background: linear-gradient(90deg, rgba(240, 253, 250, 0.95) 0%, rgba(255, 255, 255, 0.95) 100%);
        border-left: 4px solid #14b8a6;
        border-top: 1px solid #e2e8f0;
        border-right: 1px solid #e2e8f0;
        border-bottom: 1px solid #e2e8f0;
        padding: 0.6rem 0.85rem;
        border-radius: 8px;
        margin-bottom: 0.5rem;
        font-size: 0.94rem;
        color: #1e293b;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading ONNX image model...")
def load_classifier() -> DentalClassifier:
    return DentalClassifier(model_path=ONNX_PATH, meta_path=META_PATH)


st.markdown(
    """
    <div class="hero-banner">
      <h1>🦷 Oral Hygiene Awareness Helper</h1>
      <p>Upload a clear oral image to view an educational model prediction, confidence score, and general preventive hygiene habits.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    "**Disclaimer:** For educational and informational purposes only. This app does **not** diagnose conditions, "
    "recommend medications, or replace professional dental care. Please consult a qualified dentist for any oral health concern."
)

if not ONNX_PATH.exists() or not META_PATH.exists():
    st.error(
        "Missing model files in `models/`. Please ensure `efficientnet_b0_oral.onnx` and "
        "`model_meta.json` are inside the `models/` folder."
    )
    st.stop()

classifier = load_classifier()

left_col, right_col = st.columns([1, 1.25], gap="large")

with left_col:
    with st.container(border=True):
        st.subheader("1. Upload Image")
        uploaded_file = st.file_uploader(
            "Choose a JPG, PNG, or WEBP image",
            type=["jpg", "jpeg", "png", "webp"],
            help="Images are processed in memory and not saved permanently.",
        )

        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            try:
                preview_img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
                st.image(preview_img, caption="Uploaded image preview", use_container_width=True)
            except Exception:
                st.error("Could not read this file as an image. Please upload another photo.")
                uploaded_file = None

        analyze_clicked = st.button(
            "Analyze Image",
            type="primary",
            use_container_width=True,
            disabled=(uploaded_file is None),
        )

with right_col:
    with st.container(border=True):
        st.subheader("2. Prediction & Hygiene Tips")

        if uploaded_file is None:
            st.write("Upload an image on the left and click **Analyze Image** to see results.")
        elif not analyze_clicked:
            st.write("Ready when you are—click **Analyze Image** to run the model.")
        else:
            with st.spinner("Running prediction..."):
                try:
                    result = classifier.predict_bytes(uploaded_file.getvalue())
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")
                    st.stop()

            st.markdown(
                f'<div class="category-pill">Top Match: {result["predicted_class"]}</div>',
                unsafe_allow_html=True,
            )
            st.metric("Confidence Score", f"{result['confidence_percent']}%")

            if result["low_confidence"] and result["low_confidence_note"]:
                st.warning(result["low_confidence_note"])

            st.markdown("**Class Confidence Breakdown**")
            for item in result["ranked_predictions"]:
                st.progress(
                    min(max(item["probability"], 0.0), 1.0),
                    text=f"{item['label']} — {item['confidence']}%",
                )

            st.markdown("**General Preventive Tips**")
            for tip in result["preventive_tips"]:
                st.markdown(f'<div class="tip-item">{tip}</div>', unsafe_allow_html=True)

            st.caption(result["disclaimer"])