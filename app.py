
import pandas as pd
import streamlit as st
from PIL import Image

from src.inference import predict
from src.models import CLASSES, NAMES, ROOT, checkpoint, load_model
from src.ui import apply_ui, home_extra, sidebar_info


RES = ROOT / "results"

st.set_page_config(
    page_title="Poultry Health AI",
    page_icon="🐔",
    layout="wide"
)

NOTE = (
    "Alat klasifikasi citra untuk penelitian dan edukasi, "
    "bukan diagnosis veteriner."
)

INFO = {
    "Healthy": "Kotoran dari ayam berlabel sehat.",
    "Coccidiosis": "Label untuk penyakit parasit usus (Eimeria).",
    "Salmonella": "Label untuk infeksi bakteri Salmonella.",
    "New Castle Disease": "Label untuk penyakit virus Newcastle."
}

# Model dimuat satu kali dan digunakan kembali selama sesi aplikasi.
get_model = st.cache_resource(load_model)


def results():
    """Membaca hasil evaluasi model."""
    f = RES / "comparison_results.csv"

    if f.exists():
        return pd.read_csv(f).set_index("model")

    return None


def show(name):
    """Menampilkan gambar hasil evaluasi jika tersedia."""
    f = RES / name

    if f.exists():
        st.image(str(f), use_container_width=True)


# =========================================================
# BERANDA
# =========================================================

def home():
    st.title("🐔 Poultry Health AI")

    st.write(
        "Klasifikasi kondisi kesehatan unggas berdasarkan citra "
        "kotoran menggunakan model Deep Learning."
    )

    st.write(
        "Aplikasi ini membandingkan MobileNetV2 dan ResNet50 "
        "untuk mengklasifikasikan empat kondisi kesehatan unggas."
    )

    a, b, c = st.columns(3)

    a.metric("Gambar asli", "8.067")
    b.metric("Setelah dibersihkan", "7.695")
    c.metric("Kelas target", "4")

    st.divider()

    st.subheader("Performa model pada data test")

    r = results()

    if r is None:
        st.info("Performa model belum diuji.")
    else:
        columns = [
            col for col in [
                "accuracy",
                "macro_f1",
                "inference_ms",
                "inference_ms_p95"
            ]
            if col in r.columns
        ]

        display = r[columns].copy()
        display.index.name = "Model"

        st.dataframe(
            display,
            use_container_width=True
        )

    st.warning(NOTE)

    home_extra()


# =========================================================
# KLASIFIKASI GAMBAR
# =========================================================

def classify():
    st.title("🐔 Klasifikasi Gambar")

    st.write(
        "Unggah gambar kotoran unggas untuk mendapatkan "
        "hasil klasifikasi menggunakan model Deep Learning."
    )

    up = st.file_uploader(
        "Unggah foto kotoran unggas",
        type=["jpg", "jpeg", "png"]
    )

    choice = st.radio(
        "Pilih model klasifikasi",
        [*NAMES.values(), "Bandingkan keduanya"],
        horizontal=True
    )

    st.warning(
        NOTE + " Gambar apa pun, termasuk yang bukan kotoran unggas, "
        "akan dipaksa masuk ke salah satu dari empat kelas."
    )

    if not up:
        return

    try:
        image = Image.open(up).convert("RGB")

    except Exception:
        st.error(
            "File tidak bisa dibaca sebagai gambar. "
            "Unggah JPG atau PNG lain."
        )
        return

    st.image(
        image,
        caption="Gambar yang diunggah",
        width=320
    )

    if st.button("Prediksi", type="primary"):

        keys = [
            k for k, v in NAMES.items()
            if choice in (v, "Bandingkan keduanya")
        ]

        columns = st.columns(len(keys))

        for col, key in zip(columns, keys):

            with col:

                if not checkpoint(key).exists():
                    st.error(
                        f"Model {NAMES[key]} belum tersedia. "
                        "Periksa file checkpoint."
                    )
                    continue

                try:
                    model = get_model(key)

                    prob, ms = predict(model, image)

                    best = max(prob, key=prob.get)

                    st.subheader(NAMES[key])

                    st.success(
                        f"Hasil prediksi: {best}"
                    )

                    st.metric(
                        "Confidence",
                        f"{prob[best]:.1%}",
                        help=(
                            "Skor softmax model, "
                            "bukan peluang diagnosis penyakit."
                        )
                    )

                    st.bar_chart(
                        pd.Series(
                            prob,
                            name="Probabilitas"
                        ),
                        horizontal=True,
                        color="#2FBF85"
                    )

                    st.caption(INFO[best])

                    st.caption(
                        f"Waktu inferensi: {ms:.2f} ms"
                    )

                    st.session_state.setdefault(
                        "history", []
                    ).append(
                        {
                            "file": up.name,
                            "model": NAMES[key],
                            "prediksi": best,
                            **{
                                c: round(prob[c], 4)
                                for c in CLASSES
                            },
                            "ms": round(ms, 2),
                            "catatan": NOTE
                        }
                    )

                except Exception as e:
                    st.error(
                        f"Gagal melakukan prediksi: {e}"
                    )

    # Riwayat prediksi
    if st.session_state.get("history"):

        h = pd.DataFrame(
            st.session_state["history"]
        )

        st.divider()

        st.subheader("📋 Riwayat Prediksi Sesi")

        st.dataframe(
            h.drop(columns="catatan"),
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            "⬇️ Unduh Laporan Prediksi CSV",
            h.to_csv(index=False).encode("utf-8-sig"),
            "laporan_prediksi.csv",
            "text/csv"
        )


# =========================================================
# PERBANDINGAN MODEL
# =========================================================

def compare():
    st.title("📊 Perbandingan Model")

    st.write(
        "Evaluasi performa MobileNetV2 dan ResNet50 "
        "menggunakan data test yang sama."
    )

    r = results()

    if r is None:
        st.info(
            "Hasil evaluasi belum tersedia. "
            "Jalankan scripts/evaluate_models.py terlebih dahulu."
        )
        return

    st.subheader("Tabel Perbandingan")

    st.dataframe(
        r.T,
        use_container_width=True
    )

    st.divider()

    st.subheader("Grafik Perbandingan Model")

    show("model_comparison.png")

    st.divider()

    st.subheader("Confusion Matrix dan Riwayat Training")

    cols = st.columns(2)

    for col, key in zip(cols, NAMES):

        with col:

            st.markdown(f"**{NAMES[key]}**")

            show(f"confusion_matrix_{key}.png")

            show(f"{key}_training.png")

    st.divider()

    st.subheader("Analisis Hasil")

    metrics = [
        ("Accuracy", "accuracy"),
        ("Macro F1", "macro_f1"),
        *[
            (f"Recall {c}", f"recall_{c}")
            for c in CLASSES
        ]
    ]

    for label, col in metrics:

        if col in r.columns:

            st.write(
                f"**{label} tertinggi:** "
                f"{r[col].idxmax()} "
                f"({r[col].max():.4f})"
            )

    if "inference_ms" in r.columns:

        st.write(
            f"**Inferensi tercepat:** "
            f"{r['inference_ms'].idxmin()}"
        )

    st.info(
        "MobileNetV2 menggunakan depthwise separable convolution "
        "sehingga relatif ringan. ResNet50 menggunakan residual "
        "connection dan arsitektur yang lebih dalam."
    )


# =========================================================
# DATASET EXPLORER
# =========================================================

def explorer():
    st.title("🗂️ Dataset Explorer")

    st.write(
        "Eksplorasi dataset yang digunakan dalam proyek "
        "Poultry Health AI."
    )

    st.subheader("Distribusi Kelas")

    show("class_distribution.png")

    f = RES / "split_summary.csv"

    if f.exists():

        st.subheader("Pembagian Dataset")

        st.dataframe(
            pd.read_csv(f),
            hide_index=True,
            use_container_width=True
        )

    st.subheader("Contoh Gambar Dataset")

    show("sample_images.png")

    st.divider()

    st.subheader("Preprocessing dan Augmentasi")

    st.write(
        "Preprocessing: resize 224×224 dan normalisasi ImageNet."
    )

    st.write(
        "Augmentasi training: flip horizontal, rotasi ±10°, "
        "geser 5%, skala 0,95–1,05, serta perubahan brightness "
        "dan contrast."
    )


# =========================================================
# TENTANG PROYEK
# =========================================================

def about():
    st.title("🐔 Tentang Poultry Health AI")

    st.write(
        "Poultry Health AI merupakan aplikasi berbasis kecerdasan "
        "buatan untuk mengklasifikasikan kondisi kesehatan unggas "
        "berdasarkan citra kotoran."
    )

    st.write(
        "Proyek ini dikembangkan sebagai bagian dari Ujian Akhir "
        "Praktikum mata kuliah Pembelajaran Mesin, Program Studi "
        "Informatika, Universitas Muhammadiyah Malang."
    )

    st.divider()

    # Tujuan proyek
    st.subheader("🎯 Tujuan Proyek")

    st.write(
        "Menerapkan dan membandingkan dua model Deep Learning, "
        "yaitu MobileNetV2 dan ResNet50, untuk mengklasifikasikan "
        "citra ke dalam empat kategori kesehatan unggas."
    )

    class_cols = st.columns(4)

    classes = [
        ("Healthy", "Kondisi sehat"),
        ("Coccidiosis", "Penyakit parasit"),
        ("Salmonella", "Infeksi bakteri"),
        ("New Castle Disease", "Penyakit virus")
    ]

    for col, (name, description) in zip(class_cols, classes):

        with col:
            st.markdown(f"**{name}**")
            st.caption(description)

    st.divider()

    # Teknologi
    st.subheader("🛠️ Teknologi yang Digunakan")

    tech1, tech2 = st.columns(2)

    with tech1:
        st.markdown("- Python")
        st.markdown("- PyTorch")
        st.markdown("- Streamlit")

    with tech2:
        st.markdown("- Transfer Learning")
        st.markdown("- ImageNet Pretrained Weights")
        st.markdown("- NVIDIA GPU")

    st.divider()

    # Fitur aplikasi
    st.subheader("✨ Fitur Aplikasi")

    features = [
        "Klasifikasi gambar menggunakan MobileNetV2 dan ResNet50.",
        "Perbandingan hasil prediksi dan confidence.",
        "Visualisasi performa dan confusion matrix.",
        "Riwayat prediksi selama sesi aplikasi.",
        "Unduh laporan prediksi dalam format CSV.",
        "Eksplorasi distribusi dan pembagian dataset."
    ]

    for feature in features:
        st.markdown(f"- {feature}")

    st.divider()

    # Hasil evaluasi
    st.subheader("📊 Hasil Evaluasi Model")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**MobileNetV2**")
        st.metric("Accuracy", "97,21%")
        st.metric("Macro F1", "96,69%")
        st.metric("Inferensi GPU", "3,39 ms")

    with col2:
        st.markdown("**ResNet50**")
        st.metric("Accuracy", "97,30%")
        st.metric("Macro F1", "97,17%")
        st.metric("Inferensi GPU", "6,91 ms")

    st.caption(
        "Pengujian menggunakan 1.149 gambar pada test set internal. "
        "Waktu inferensi merupakan pengukuran forward-only, batch 1, "
        "dengan sinkronisasi GPU."
    )

    st.divider()

    # Catatan penggunaan
    st.subheader("⚠️ Batasan Penggunaan")

    st.warning(
        "Aplikasi ini dibuat untuk keperluan penelitian dan edukasi, "
        "bukan sebagai alat diagnosis veteriner. Skor confidence "
        "merupakan keluaran model dan bukan peluang diagnosis penyakit. "
        "Hasil prediksi perlu dikonfirmasi melalui pemeriksaan "
        "lebih lanjut oleh tenaga ahli."
    )

    st.caption(
        "Poultry Health AI | UAP Pembelajaran Mesin | Informatika UMM"
    )


# =========================================================
# NAVIGASI APLIKASI
# =========================================================

page = st.navigation([
    st.Page(
        home,
        title="Beranda",
        icon="🏠"
    ),
    st.Page(
        classify,
        title="Klasifikasi gambar",
        icon="🐔"
    ),
    st.Page(
        compare,
        title="Perbandingan model",
        icon="📊"
    ),
    st.Page(
        explorer,
        title="Dataset Explorer",
        icon="🗂️"
    ),
    st.Page(
        about,
        title="Tentang proyek",
        icon="ℹ️"
    )
])

apply_ui()
sidebar_info()
page.run()
