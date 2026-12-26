"""NeuroScan AI - demo klasifikasi tumor otak dari citra MRI."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).parent
MODELS, REPORTS = ROOT / "models", ROOT / "reports"
FILES = {"Custom CNN": "cnn.keras", "MobileNetV2": "mobilenetv2.keras"}

st.set_page_config(page_title="NeuroScan AI", page_icon="🧠", layout="wide")


@st.cache_resource
def load_models():
    return {n: tf.keras.models.load_model(MODELS / f) for n, f in FILES.items()}


def grad_cam(model, x, class_idx):
    """Heatmap area gambar yang paling memengaruhi prediksi."""
    target = "last_conv" if model.name == "custom_cnn" else "mobilenetv2"
    with tf.GradientTape() as tape:
        h, features = tf.convert_to_tensor(x), None
        for layer in model.layers:
            h = layer(h, training=False)
            if layer.name.startswith(target):
                features = h
                tape.watch(features)
        score = h[:, class_idx]
    grads = tape.gradient(score, features)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1))[0].numpy()
    return cam / (cam.max() + 1e-8)


def overlay(image, cam):
    heat = Image.fromarray(np.uint8(cam * 255)).resize(image.size)
    color = matplotlib.colormaps["jet"](np.array(heat) / 255)[..., :3]
    return Image.blend(image, Image.fromarray(np.uint8(color * 255)), 0.4)


st.title("🧠 NeuroScan AI")
st.caption("Klasifikasi tumor otak dari citra MRI dengan Custom CNN dan MobileNetV2")
st.warning("Proyek akademik. Hasilnya bukan diagnosis medis.")

if not all((MODELS / f).exists() for f in [*FILES.values(), "classes.json"]):
    st.error("Model belum ada. Jalankan notebooks/training.ipynb dulu.")
    st.stop()

models = load_models()
classes = json.loads((MODELS / "classes.json").read_text())
tab_pred, tab_eval = st.tabs(["Prediksi", "Perbandingan model"])

with tab_pred:
    choice = st.radio("Model", ["MobileNetV2", "Custom CNN", "Ensemble"], horizontal=True)
    upload = st.file_uploader("Unggah citra MRI (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if upload:
        image = Image.open(upload).convert("RGB")
        size = models["Custom CNN"].input_shape[1]
        # disamakan dengan resize bilinear di pipeline training
        x = tf.image.resize(np.array(image), (size, size)).numpy()[None]
        used = list(FILES) if choice == "Ensemble" else [choice]
        probs = np.mean([models[n].predict(x, verbose=0)[0] for n in used], axis=0)
        top = int(probs.argmax())

        left, right = st.columns(2)
        with left:
            st.image(image, caption="Citra asli", use_container_width=True)
        with right:
            cam_model = "MobileNetV2" if choice == "Ensemble" else choice
            st.image(overlay(image, grad_cam(models[cam_model], x, top)),
                     caption=f"Grad-CAM ({cam_model})", use_container_width=True)
        st.metric("Prediksi", classes[top], f"keyakinan {probs[top]:.1%}", delta_color="off")
        st.bar_chart(pd.DataFrame({"probabilitas": probs}, index=classes))

with tab_eval:
    path = MODELS / "metrics.json"
    if path.exists():
        st.dataframe(pd.DataFrame(json.loads(path.read_text())).T.style.format("{:.4f}"))
    for img in sorted(REPORTS.glob("*.png")):
        st.image(str(img), caption=img.stem)
