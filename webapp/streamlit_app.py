"""Public web demo: Brain MRI classifier (VGG16, dynamic-range int8 TFLite)."""
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
LABELS = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
MODEL = Path(__file__).resolve().parent.parent / "models" / "VGG16_dynamic_int8.tflite"


def preprocess(rgb):
    """Same steps as training (common.py)."""
    rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def predict(model_bytes, rgb):
    net = Interpreter(model_content=model_bytes)
    net.allocate_tensors()
    x = preprocess(rgb).astype(np.float32)[None]
    net.set_tensor(net.get_input_details()[0]["index"], x)
    net.invoke()
    return net.get_tensor(net.get_output_details()[0]["index"])[0]


@st.cache_resource
def load_model():
    return MODEL.read_bytes()


st.set_page_config(page_title="Brain MRI Tumor Classifier", page_icon="🧠", layout="wide")
st.title("🧠 Brain MRI Tumor Classification")
st.caption("VGG16 · 97.8% test accuracy · 14 MB quantized model")

left, right = st.columns(2, gap="large")
with left:
    upload = st.file_uploader("Upload a brain MRI scan", type=["jpg", "jpeg", "png"])
    if upload:
        image = np.array(Image.open(upload).convert("RGB"))
        st.image(image, use_container_width=True)

with right:
    if upload:
        probs = predict(load_model(), image)
        top = int(np.argmax(probs))
        st.success(f"### {LABELS[top]}  ({probs[top] * 100:.1f}%)")
        for i in np.argsort(probs)[::-1]:
            st.progress(min(float(probs[i]), 1.0), text=f"{LABELS[i]}: {probs[i] * 100:.1f}%")
        st.image(preprocess(image), caption="What the model sees (blur + CLAHE)", width=260)
    else:
        st.info("Upload an image to see the prediction.")

st.warning("Educational project only. Not a medical diagnostic tool.")
