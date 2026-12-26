from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

st.set_page_config(
    page_title="Klasifikasi Hewan Ternak & Satwa Pengganggu",
    layout="wide",
)

MODEL_DIR = Path("models")
IMG_SIZE = (224, 224)

# Sesuaikan urutan kelas ini dengan class_names hasil training di notebook
CLASS_NAMES = [
    "Armadillos", "Bear", "Birds", "Cow", "Crocodile",
    "Deer", "Elephant", "Goat", "Horse", "Jaguar",
    "Monkey", "Rabbit", "Skunk", "Tiger", "Wild Boar",
]


@st.cache_resource
def load_model_safe(filename: str):
    path = MODEL_DIR / filename
    if not path.exists():
        return None
    return tf.keras.models.load_model(path)


def preprocess_image(img: Image.Image, arch: str) -> np.ndarray:
    resized = img.convert("RGB").resize(IMG_SIZE)
    arr = tf.keras.utils.img_to_array(resized)
    arr = np.expand_dims(arr, axis=0)
    if arch == "mobilenet":
        return tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return tf.keras.applications.resnet50.preprocess_input(arr)


st.title("Klasifikasi Hewan Ternak dan Satwa Pengganggu Peternakan")
st.caption("Perbandingan transfer learning MobileNetV2 dan ResNet50 (Farm Harmful Animals Dataset)")

uploaded = st.file_uploader("Upload gambar hewan", type=["jpg", "jpeg", "png"])
selected_arch = st.sidebar.selectbox("Pilih model utama", ["MobileNetV2", "ResNet50", "Bandingkan Keduanya"])

mobilenet = load_model_safe("mobilenetv2_farm_animals.keras")
resnet = load_model_safe("resnet50_farm_animals.keras")

if uploaded is not None:
    image = Image.open(uploaded)
    col_img, col_res = st.columns([1, 1.4])

    with col_img:
        st.image(image, caption="Gambar input", use_container_width=True)

    with col_res:
        targets = []
        if selected_arch in ("MobileNetV2", "Bandingkan Keduanya"):
            targets.append(("MobileNetV2", "mobilenet", mobilenet))
        if selected_arch in ("ResNet50", "Bandingkan Keduanya"):
            targets.append(("ResNet50", "resnet", resnet))

        for label, arch_key, model in targets:
            st.subheader(label)
            if model is None:
                st.warning(f"File model untuk {label} belum ditemukan di folder `models/`.")
                continue

            batch = preprocess_image(image, arch_key)
            probs = model.predict(batch, verbose=0)[0]
            top_idx = int(np.argmax(probs))
            top_class = CLASS_NAMES[top_idx] if top_idx < len(CLASS_NAMES) else f"Class_{top_idx}"
            st.metric("Prediksi", top_class, f"{probs[top_idx] * 100:.2f}%")

            top3_idx = np.argsort(probs)[::-1][:3]
            st.write({
                (CLASS_NAMES[i] if i < len(CLASS_NAMES) else f"Class_{i}"): round(float(probs[i]), 4)
                for i in top3_idx
            })