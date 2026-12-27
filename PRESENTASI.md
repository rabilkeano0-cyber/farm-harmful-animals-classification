# Tanya jawab untuk asisten
1. Topik: foto kotoran mudah diambil tanpa menyentuh ayam dan relevan untuk peternak.
2. MobileNetV2: ringan (sekitar 3,5 juta parameter asli), cocok untuk web.
3. ResNet50: lebih dalam (sekitar 25,6 juta parameter asli), pembanding berkapasitas besar.
4. Beda: inverted residual + depthwise separable convolution vs bottleneck residual block.
5. Transfer learning: memakai bobot yang sudah dilatih, lalu disesuaikan dengan tugas baru.
6. ImageNet: fitur tepi, tekstur, dan bentuk sudah terpelajari.
7. Preprocessing: RGB, resize 224, tensor, normalisasi ImageNet (sama untuk kedua model).
8. Augmentasi: menambah variasi training agar tidak mudah overfitting; hanya pada train.
9. Class imbalance: jumlah antar kelas timpang; diatasi class weights dan dinilai dengan macro F1.
10. NCD sedikit: memang begitu di sumber data (376 foto peternakan + 186 PCR). Penyebab pengumpulannya tidak saya ketahui.
11. Accuracy: porsi benar. Precision: dari yang diprediksi X, berapa benar. Recall: dari X asli, berapa ditemukan. F1: rata-rata harmonik keduanya.
12. Confusion matrix: baris label asli, kolom prediksi; diagonal berarti benar.
13. Model terbaik: ISI dari comparison_results.csv setelah training, lihat macro F1 dan recall NCD.
14. Deployment: push ke GitHub, pilih repo dan app.py di Streamlit Community Cloud.
15. Keterbatasan: bukan diagnosis, bias latar, satu wilayah, gambar asing tetap diberi kelas.
