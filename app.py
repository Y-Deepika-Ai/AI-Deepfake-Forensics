import tempfile
from pathlib import Path

import streamlit as st

from src.predictor import DeepfakePredictor


st.set_page_config(
    page_title="Deepfake Video Detection",
    page_icon="🎥",
    layout="centered"
)

st.title("🎥 Deepfake Video Detection")
st.write(
    "Upload a video to receive an experimental REAL or FAKE prediction."
)

st.info(
    "This application uses a trained MobileNetV3 + BiGRU + "
    "Temporal Attention model."
)

@st.cache_resource
def load_predictor():
    return DeepfakePredictor()


uploaded_file = st.file_uploader(
    "Choose a video",
    type=["mp4", "avi", "mov", "mkv"]
)

if uploaded_file is not None:

    st.video(uploaded_file)

    if st.button("Analyse Video", type="primary"):

        temp_path = None

        try:

            suffix = Path(uploaded_file.name).suffix or ".mp4"

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_file:

                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            with st.spinner("Analysing video..."):

                predictor = load_predictor()
                result = predictor.predict(temp_path)

            st.subheader("Prediction")

            if result["prediction"] == "REAL":
                st.success("Prediction: REAL")
            else:
                st.error("Prediction: FAKE")

            st.metric(
                "Prediction confidence",
                f'{result["confidence"] * 100:.2f}%'
            )

            st.write(
                f'Real probability: {result["real_probability"] * 100:.2f}%'
            )

            st.write(
                f'Fake probability: {result["fake_probability"] * 100:.2f}%'
            )

            st.write(
                f'Decision threshold: {result["threshold"]:.2f}'
            )

            st.caption(
                "Confidence is the model's predicted class probability. "
                "It is not a guarantee that the prediction is correct."
            )

        except Exception as error:
            st.error(f"Analysis failed: {error}")

        finally:
            if temp_path:
                Path(temp_path).unlink(missing_ok=True)


st.divider()

st.warning(
    "Research prototype only. This model can make mistakes and may "
    "not generalize to videos from other datasets, cameras, platforms, "
    "or manipulation methods. Do not use its output as definitive proof "
    "that a video is authentic or manipulated."
)
