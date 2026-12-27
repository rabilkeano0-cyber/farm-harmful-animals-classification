"""Tema gelap dan sidebar untuk Poultry Health AI."""
import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=Plus+Jakarta+Sans:wght@400;500;700&display=swap');

.stApp, .stApp p, .stApp li, .stApp label, .stApp button, .stApp input {
    font-family: 'Plus Jakarta Sans', sans-serif;
}
.stApp h1, .stApp h2, .stApp h3, .brand {
    font-family: 'Bricolage Grotesque', sans-serif;
    letter-spacing: -0.01em;
}
.stApp h1 { font-weight: 800; }
.stApp { background: #0C1512; }
header[data-testid="stHeader"] { background: transparent; }
section[data-testid="stSidebar"] {
    background: #101D18;
    border-right: 1px solid #23392F;
}
div[data-testid="stMetric"] {
    background: #14231D;
    border-left: 3px solid #E5B567;
    border-radius: 6px;
    padding: 14px 16px;
}
.stButton > button, .stDownloadButton > button {
    border-radius: 8px;
    font-weight: 700;
}
[data-testid="stFileUploaderDropzone"] {
    background: #14231D;
    border: 1px dashed #2FBF85;
}
.brand { font-size: 1.5rem; font-weight: 800; color: #E8F1EC; line-height: 1.15; }
.side-note { color: #9DB5AA; font-size: .85rem; line-height: 1.5; }
.side-row {
    display: flex; justify-content: space-between; gap: 8px;
    padding: 6px 0; border-bottom: 1px solid #23392F;
    font-size: .85rem; color: #E8F1EC;
}
.side-row b { color: #E5B567; font-variant-numeric: tabular-nums; }
.dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 8px; }
</style>
"""


def _rows(items):
    html = "".join(f'<div class="side-row"><span>{k}</span><b>{v}</b></div>' for k, v in items)
    st.markdown(html, unsafe_allow_html=True)


def apply_ui():
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar_info():
    with st.sidebar:
        st.markdown(
            '<div class="brand">🐔 Poultry Health AI</div>'
            '<p class="side-note">Klasifikasi citra kotoran unggas untuk penelitian dan edukasi.</p>',
            unsafe_allow_html=True,
        )

        st.markdown("#### Performa pada data test")
        model = st.radio("Model", ["MobileNetV2", "ResNet50"], horizontal=True,
                         label_visibility="collapsed", key="sidebar_model_info")
        acc, f1, ms = {
            "MobileNetV2": ("97,21%", "96,69%", "3,39 ms"),
            "ResNet50": ("97,30%", "97,17%", "6,91 ms"),
        }[model]
        _rows([("Accuracy", acc), ("Macro F1", f1), ("Inferensi (GPU)", ms)])

        st.markdown("#### Empat kelas")
        classes = [("#2FBF85", "Healthy"), ("#E5B567", "Coccidiosis"),
                   ("#E07A5F", "Salmonella"), ("#7FA7D9", "New Castle Disease")]
        st.markdown(
            "".join(f'<div class="side-row"><span><i class="dot" style="background:{c}"></i>{n}</span></div>'
                    for c, n in classes),
            unsafe_allow_html=True,
        )

        st.markdown("#### Dataset")
        _rows([("Gambar dipakai", "7.695"), ("Data test", "1.149")])

        st.warning("Hasil prediksi bukan diagnosis veteriner. Hubungi dokter hewan jika unggas tampak sakit.")
        st.caption("UAP Pembelajaran Mesin, Informatika UMM")


def home_extra():
    """Bagian tambahan Beranda: cara pakai, arti kelas, dan tips foto."""
    st.subheader("Cara menggunakan")
    steps = [
        ("1. Unggah foto", "Buka Klasifikasi gambar, lalu pilih file JPG atau PNG."),
        ("2. Pilih model", "MobileNetV2, ResNet50, atau bandingkan keduanya."),
        ("3. Baca hasil", "Lihat kelas dan probabilitasnya, lalu unduh laporan."),
    ]
    for col, (title, text) in zip(st.columns(3), steps):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.write(text)

    st.subheader("Kelas yang dikenali")
    classes = [
        ("Healthy", "Kategori kotoran dari unggas yang dilabeli sehat."),
        ("Coccidiosis", "Penyakit usus yang disebabkan parasit Eimeria."),
        ("Salmonella", "Infeksi bakteri dari genus Salmonella."),
        ("New Castle Disease", "Penyakit virus yang sangat menular pada unggas."),
    ]
    cols = st.columns(2)
    for i, (name, text) in enumerate(classes):
        with cols[i % 2].container(border=True):
            st.markdown(f"**{name}**")
            st.write(text)

    with st.expander("Tips mengambil foto"):
        st.markdown(
            "- Gunakan cahaya yang cukup dan merata.\n"
            "- Pastikan kotoran berada di tengah dan tidak buram.\n"
            "- Model selalu memilih satu dari empat kelas, termasuk untuk foto yang bukan kotoran."
        )