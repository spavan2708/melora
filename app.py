
import streamlit as st
import tempfile
from pathlib import Path

import numpy as np
import cv2
import pandas as pd

from PIL import Image

from src.predict import (
    load_model,
    predict_image,
    generate_gradcam
)


# ==========================================
# 1. PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="MELORA | Skin Lesion Research",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

.hero {
    padding: 30px;
    border-radius: 18px;
    background: linear-gradient(120deg, #172554, #312e81);
    margin-bottom: 28px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    margin-bottom: 8px;
}

.hero p {
    color: #c7d2fe;
    font-size: 16px;
}

.section-label {
    color: #94a3b8;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.result-card {
    padding: 24px;
    border-radius: 16px;
    border: 1px solid rgba(148,163,184,0.25);
    background: rgba(148,163,184,0.06);
    min-height: 145px;
}

.result-value {
    font-size: 27px;
    font-weight: 700;
    margin-top: 12px;
}

.disclaimer {
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #92400e;
    background: rgba(146,64,14,0.12);
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. MODEL LOADING
# ==========================================

@st.cache_resource
def get_model():
    return load_model()


# ==========================================
# 4. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🔬 MELORA")

    st.caption("Skin Lesion Research Platform")

    st.divider()

    st.markdown("### Navigation")

    st.markdown("""
    - 🏠 Overview
    - 🧪 Classification
    - 🔍 Explainability
    - 📊 Model Information
    """)

    st.divider()

    st.markdown("### Model")

    st.success("ResNet50 · Phase 5.2")

    st.caption("7 diagnostic categories")

    st.divider()

    st.caption("Academic research prototype")


# ==========================================
# 5. HERO SECTION
# ==========================================

st.html("""
<div class="hero">
    <div class="section-label">DEEP LEARNING · COMPUTER VISION</div>
    <h1>MELORA</h1>
    <p>
        An experimental skin lesion image classification
        platform powered by fine-tuned ResNet50.
    </p>
</div>
""")


# ==========================================
# 6. IMAGE UPLOAD
# ==========================================

st.markdown("## Image Classification")

st.write(
    "Upload a dermoscopic image to generate an experimental "
    "seven-class prediction."
)

uploaded_file = st.file_uploader(
    "Upload image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    left, right = st.columns([1.1, 0.9], gap="large")

    with left:

        st.markdown("### Uploaded Image")

        st.image(
            image,
            use_container_width=True
        )

        st.caption(uploaded_file.name)

    with right:

        st.markdown("### Image Details")

        st.write("**Filename:**", uploaded_file.name)

        st.write(
            "**Dimensions:**",
            f"{image.width} × {image.height}"
        )

        st.write("**Color mode:** RGB")

        st.write("**Model:** ResNet50 · Phase 5.2")

        predict_clicked = st.button(
            "🔍 Analyze Image",
            type="primary",
            use_container_width=True
        )

        if predict_clicked:

            try:

                with st.spinner("Running model inference..."):

                    model = get_model()

                    with tempfile.NamedTemporaryFile(
                        suffix=".jpg",
                        delete=False
                    ) as temp_file:

                        temp_path = Path(temp_file.name)

                        image.save(
                            temp_path,
                            format="JPEG"
                        )

                    try:

                        result = predict_image(
                            temp_path,
                            model
                        )

                    finally:

                        temp_path.unlink(missing_ok=True)

                st.session_state["prediction"] = result
                st.session_state["analyzed_image"] = image

                # Clear previous Grad-CAM when a new image is analyzed
                st.session_state.pop("gradcam", None)

            except Exception as error:

                st.error(f"Prediction failed: {error}")


# ==========================================
# 7. PREDICTION RESULTS
# ==========================================

if "prediction" in st.session_state:

    result = st.session_state["prediction"]

    st.divider()

    st.markdown("## Classification Results")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(f"""
        <div class="result-card">

            <div class="section-label">
                PREDICTED CLASS
            </div>

            <div class="result-value">
                {result["class_name"]}
            </div>

        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown(f"""
        <div class="result-card">

            <div class="section-label">
                CALIBRATED MODEL CONFIDENCE
            </div>

            <div class="result-value">
                {result["confidence"]:.2%}
            </div>

        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Class-wise Scores")

    st.caption(
        "Probabilities use temperature scaling fitted on the validation set. "
        "Confidence scores are model outputs, not clinical probabilities "
        "or diagnostic certainty."
    )

    scores_df = pd.DataFrame({
        "Class": list(result["probabilities"].keys()),
        "Score": list(result["probabilities"].values())
    })

    scores_df = scores_df.sort_values(
        "Score",
        ascending=False
    )

    st.bar_chart(
        scores_df.set_index("Class"),
        horizontal=True
    )

    st.dataframe(
        scores_df.style.format({
            "Score": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# 8. GRAD-CAM
# ==========================================

if "prediction" in st.session_state:

    st.divider()

    st.markdown("## Visual Explainability")

    st.write(
        "Generate a Grad-CAM visualization of the regions "
        "that contributed to the model's predicted class."
    )

    if st.button(
        "Generate Grad-CAM",
        use_container_width=True
    ):

        try:

            with st.spinner("Generating heatmap..."):

                model = get_model()

                cam = generate_gradcam(
                    st.session_state["analyzed_image"],
                    model
                )

                original = np.array(
                    st.session_state["analyzed_image"].convert("RGB")
                )

                original = cv2.resize(
                    original,
                    (224, 224)
                )

                heatmap = cv2.applyColorMap(
                    np.uint8(255 * cam),
                    cv2.COLORMAP_JET
                )

                heatmap = cv2.cvtColor(
                    heatmap,
                    cv2.COLOR_BGR2RGB
                )

                overlay = cv2.addWeighted(
                    original,
                    0.6,
                    heatmap,
                    0.4,
                    0
                )

                st.session_state["gradcam"] = {
                    "original": original,
                    "overlay": overlay
                }

        except Exception as error:

            st.error(f"Grad-CAM failed: {error}")


    if "gradcam" in st.session_state:

        cam_result = st.session_state["gradcam"]

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### Original")

            st.image(
                cam_result["original"],
                use_container_width=True
            )

        with col2:

            st.markdown("### Grad-CAM Overlay")

            st.image(
                cam_result["overlay"],
                use_container_width=True
            )

        st.caption(
            "Grad-CAM is an approximate model attribution "
            "visualization, not a medical segmentation."
        )


# ==========================================
# 9. DISCLAIMER
# ==========================================

st.divider()

st.markdown("""
<div class="disclaimer">

<strong>⚠️ Research Prototype Disclaimer</strong>

<br><br>

This application is an experimental academic machine learning
project and is not a clinically validated diagnostic system.

Predictions and confidence scores must not be used for
medical diagnosis, treatment decisions, or self-assessment.

Consult a qualified healthcare professional for medical concerns.

</div>
""", unsafe_allow_html=True)


# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "MELORA · PyTorch · ResNet50 · Grad-CAM · Streamlit"
)
