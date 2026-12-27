# 🐔 Poultry Health AI

**Poultry Health AI** adalah aplikasi berbasis Deep Learning untuk mengklasifikasikan kondisi kesehatan unggas berdasarkan citra kotoran menggunakan dua arsitektur Convolutional Neural Network (CNN), yaitu **MobileNetV2** dan **ResNet50**.

Proyek ini dikembangkan sebagai bagian dari Ujian Akhir Praktikum (UAP) mata kuliah Pembelajaran Mesin, Program Studi Informatika, Universitas Muhammadiyah Malang.

> **Catatan:** Aplikasi ini dibuat untuk keperluan penelitian dan edukasi, bukan sebagai alat diagnosis veteriner.

---

## 👨‍💻 1. Informasi Pengembang

| Keterangan | Informasi |
|---|---|
| Nama | Muhammad Rabil Keano Azario |
| NIM | 202510370110138 |
| Program Studi | Informatika |
| Fakultas | Fakultas Teknik |
| Universitas | Universitas Muhammadiyah Malang |
| Mata Kuliah | Pembelajaran Mesin |
| Jenis Proyek | Ujian Akhir Praktikum (UAP) |

---

## 📌 2. Project Overview

Poultry Health AI merupakan aplikasi web berbasis Streamlit yang digunakan untuk mengklasifikasikan citra kotoran unggas ke dalam empat kategori:

1. Healthy
2. Coccidiosis
3. Salmonella
4. New Castle Disease

Aplikasi ini mengimplementasikan dan membandingkan dua model Deep Learning, yaitu MobileNetV2 dan ResNet50.

### Fitur Aplikasi

- Klasifikasi gambar menggunakan MobileNetV2.
- Klasifikasi gambar menggunakan ResNet50.
- Perbandingan prediksi kedua model.
- Visualisasi confidence setiap kelas.
- Pengukuran waktu inferensi.
- Riwayat hasil prediksi.
- Unduhan laporan prediksi dalam format CSV.
- Visualisasi perbandingan performa model.
- Confusion matrix.
- Grafik riwayat training.
- Dataset Explorer untuk melihat distribusi dan pembagian dataset.

---

## 🎯 3. Background

Penyakit unggas seperti Coccidiosis, Salmonellosis, dan Newcastle Disease dapat memengaruhi kesehatan serta produktivitas peternakan.

Pemeriksaan laboratorium membutuhkan fasilitas dan tenaga ahli. Oleh karena itu, klasifikasi citra kotoran unggas diteliti sebagai pendekatan berbasis kecerdasan buatan yang berpotensi membantu proses penapisan awal.

Proyek ini menerapkan teknologi Deep Learning untuk mempelajari karakteristik citra dan mengklasifikasikannya ke dalam kategori yang telah ditentukan.

---

## ❓ 4. Problem Statement

1. Apakah citra kotoran unggas dapat diklasifikasikan ke dalam empat kategori menggunakan pendekatan Transfer Learning?
2. Bagaimana perbandingan MobileNetV2 dan ResNet50 berdasarkan performa klasifikasi?
3. Bagaimana perbandingan efisiensi kedua model berdasarkan ukuran arsitektur dan waktu inferensi?

---

## 🎯 5. Project Objectives

- Mengembangkan model klasifikasi citra menggunakan MobileNetV2 dan ResNet50.
- Melatih dan mengevaluasi kedua model menggunakan pembagian dataset yang sama.
- Membandingkan performa dan efisiensi kedua model.
- Mengimplementasikan model ke dalam aplikasi web berbasis Streamlit.
- Menyediakan antarmuka untuk melakukan klasifikasi dan mengeksplorasi hasil evaluasi.

---

## 📂 6. Dataset Description

Dataset yang digunakan terdiri dari **8.067 gambar JPG** dengan label yang tersedia pada file `train_data.csv`.

### Distribusi Dataset

| Kelas | Data Asli | Setelah Dibersihkan | Train | Validation | Test |
|---|---:|---:|---:|---:|---:|
| Healthy | 2.404 | 2.366 | 1.630 | 382 | 354 |
| Coccidiosis | 2.476 | 2.327 | 1.646 | 318 | 363 |
| Salmonella | 2.625 | 2.442 | 1.712 | 371 | 359 |
| New Castle Disease | 562 | 560 | 409 | 78 | 73 |
| **Total** | **8.067** | **7.695** | **5.397** | **1.149** | **1.149** |

### Hasil Audit Dataset

- Seluruh 8.067 gambar yang diaudit dapat dibaca.
- Ditemukan 648 file duplikat piksel dalam 295 kelompok.
- Ditemukan 374 kelompok gambar terkait, termasuk duplikat atau gambar yang mirip.
- Ditemukan 26 kelompok dengan label yang bertentangan.
- Manifest dataset akhir berisi 7.695 gambar.

---

## 🌐 7. Dataset Source

Dataset diperoleh dari Kaggle dengan nama **Chicken Disease Image Classification**.

Sumber penelitian asli dari Tanzania oleh Machuve dan rekan-rekan:

- [Data berlabel dari peternakan – Zenodo](https://zenodo.org/record/4628934)
- [Data beranotasi PCR – Zenodo](https://zenodo.org/record/5801834)

File yang memiliki awalan `pcr` berasal dari data beranotasi PCR.

---

## 🧹 8. Data Preprocessing

Tahapan persiapan dataset meliputi:

1. Menghapus 38 gambar identik dengan label yang bertentangan dan 334 salinan duplikat. File asli tidak diubah.
2. Membagi dataset dengan rasio sekitar 70:15:15.
3. Menggunakan pendekatan stratified group splitting.
4. Menggunakan `StratifiedGroupKFold` dengan seed 42 agar gambar dalam kelompok yang sama tidak tersebar ke split berbeda.
5. Melakukan resize gambar menjadi 224 × 224 piksel.
6. Melakukan normalisasi menggunakan statistik ImageNet.

### Data Augmentation

Augmentasi hanya diterapkan pada data training:

- Horizontal Flip.
- Rotasi ±10°.
- Translasi 5%.
- Skala 0,95–1,05.
- Brightness 0,2.
- Contrast 0,2.

Hue dan saturasi tidak diubah.

---

## 🧠 9. Model Architecture

Dua model Deep Learning digunakan dalam penelitian ini.

| Model | Karakteristik | Jumlah Parameter |
|---|---|---:|
| MobileNetV2 | Depthwise separable convolution dan inverted residual | ±2,2 juta |
| ResNet50 | Arsitektur 50 lapisan dengan residual connection | ±23,5 juta |

Kedua model menggunakan bobot pretrained ImageNet (`IMAGENET1K_V2`).

Layer klasifikasi terakhir disesuaikan menjadi empat output sesuai jumlah kelas dataset.

---

## ⚙️ 10. Training Configuration

Konfigurasi pelatihan model:

| Konfigurasi | Nilai |
|---|---|
| Batch Size | 16 |
| Maksimal Epoch | 15 |
| Optimizer | AdamW |
| Loss Function | CrossEntropyLoss dengan class weights |
| Scheduler | ReduceLROnPlateau |
| Early Stopping | Patience 4 |
| Mixed Precision | Aktif |
| Perangkat | NVIDIA GeForce RTX 3050 Laptop GPU 4 GB |

### Strategi Fine-Tuning

- Epoch 1–3: melatih classification head dengan learning rate 0,001.
- Epoch 4 dan seterusnya: melakukan fine-tuning seluruh jaringan dengan learning rate 0,0001.

### Hasil Training

| Model | Epoch Terbaik | Berhenti di Epoch | Macro F1 Validasi |
|---|---:|---:|---:|
| MobileNetV2 | 8 | 12 | 0,9770 |
| ResNet50 | 7 | 11 | 0,9816 |

---

## 📊 11. Evaluation Metrics

Evaluasi dilakukan menggunakan beberapa metrik:

- Accuracy.
- Precision.
- Recall.
- Macro F1-score.
- Weighted F1-score.
- Confusion Matrix.
- Waktu inferensi.

**Macro F1-score** digunakan sebagai salah satu metrik utama karena jumlah sampel setiap kelas tidak seimbang.

Pengukuran waktu inferensi GPU dilakukan dengan batch size 1 dan sinkronisasi CUDA. Angka tersebut mengukur proses forward pass model, bukan keseluruhan waktu pemrosesan gambar.

---

## 🏆 12. Model Comparison

Hasil evaluasi menggunakan **1.149 gambar pada test set**.

### Tabel Perbandingan

| Metrik | MobileNetV2 | ResNet50 |
|---|---:|---:|
| Accuracy | 97,21% | 97,30% |
| Macro Precision | 96,44% | 96,81% |
| Macro Recall | 96,94% | 97,57% |
| Macro F1 | 96,69% | 97,17% |
| Weighted F1 | 97,22% | 97,31% |
| Recall Healthy | 95,48% | 97,18% |
| Recall Coccidiosis | 98,07% | 96,97% |
| Recall Salmonella | 98,33% | 97,49% |
| Recall New Castle Disease | 95,89% | 98,63% |
| Penyakit diprediksi Healthy | 12 | 17 |
| Accuracy data farm (957 gambar) | 98,43% | 98,75% |
| Accuracy data PCR (192 gambar) | 91,15% | 90,10% |
| Inferensi GPU (median per gambar) | 3,39 ms | 6,91 ms |

### Grafik Perbandingan Model

![Grafik Perbandingan Model](results/model_comparison.png)

### Confusion Matrix

| MobileNetV2 | ResNet50 |
|---|---|
| ![Confusion Matrix MobileNetV2](results/confusion_matrix_mobilenetv2.png) | ![Confusion Matrix ResNet50](results/confusion_matrix_resnet50.png) |

### Riwayat Training

**MobileNetV2**

![Training MobileNetV2](results/mobilenetv2_training.png)

**ResNet50**

![Training ResNet50](results/resnet50_training.png)

### Analisis Hasil

- Kedua model menghasilkan performa yang hampir sama dengan selisih accuracy sekitar satu gambar pada test set.
- ResNet50 memperoleh Macro F1 dan Macro Recall yang sedikit lebih tinggi.
- MobileNetV2 memiliki recall lebih tinggi pada kelas Coccidiosis dan Salmonella.
- MobileNetV2 memiliki waktu inferensi lebih cepat dan jumlah parameter lebih sedikit.
- Kesalahan klasifikasi penyakit menjadi Healthy masih ditemukan pada kedua model.

**Kesimpulan perbandingan:** ResNet50 sedikit unggul pada beberapa metrik klasifikasi keseluruhan, sedangkan MobileNetV2 lebih efisien dari sisi ukuran model dan kecepatan inferensi.

---

## 🖥️ 13. Application Screenshots

Screenshot berikut digunakan untuk mendokumentasikan tampilan aplikasi Poultry Health AI.

### 13.1 Halaman Beranda Gambar
![alt text](docs/screenshots/beranda.png)

### 13.2 Halaman Klasifikasi Gambar
![alt text](docs/screenshots/klasifikasi.png)

### 13.3 Halaman Perbandingan Model
![alt text](docs/screenshots/perbandingan1.png)
![alt text](docs/screenshots/perbandingan2.png)

### 13.3 Halaman Tentang Proyek
![alt text](docs/screenshots/tentang.png)

### 13.4 Halaman Dataset Explorer
![alt text](docs/screenshots/eksplorer1.png) ![alt text](docs/screenshots/eksplorer2.png)

> Simpan screenshot aplikasi di dalam folder `docs/screenshots/` dengan nama file sesuai referensi gambar di atas.

---

## 🔗 14. Project Links & Deployment

Bagian ini digunakan untuk mencantumkan tautan repositori GitHub dan aplikasi yang telah di-deploy agar proyek dapat diakses secara online.

| Keterangan | Link |
|---|---|
| GitHub Repository | https://github.com/rabilkeano0-cyber/farm-harmful-animals-classification.git |
| Live Application / Deployment | https://poultry-health-ai.streamlit.app/ |
| Local Application | `http://localhost:8501` |

### Deployment Information

**Status GitHub:** Belum dipublikasikan.

**Status Deployment:** Belum dilakukan.

**Platform Aplikasi:** Streamlit.

**Live Demo:** Akan tersedia setelah proses deployment selesai.

> Setelah deployment berhasil, ganti placeholder Live Application dengan URL publik aplikasi, misalnya URL Streamlit Community Cloud.

---

## 🛠️ 15. Project Structure

Berikut merupakan struktur utama direktori proyek Poultry Health AI.

```text
Poultry_Health_AI/
│
├── app.py
├── README.md
├── pyproject.toml
├── pdm.lock
│
├── datasets/
│   ├── raw/
│   └── splits/
│       └── manifest.csv
│
├── models/
│   ├── mobilenetv2_best.pth
│   └── resnet50_best.pth
│
├── notebooks/
│   └── experiments.ipynb
│
├── results/
│   ├── audit_log.txt
│   ├── audit_report.csv
│   ├── classification_report.txt
│   ├── class_distribution.png
│   ├── comparison_results.csv
│   ├── confusion_matrix_mobilenetv2.png
│   ├── confusion_matrix_resnet50.png
│   ├── duplicate_pairs.csv
│   ├── mobilenetv2_history.csv
│   ├── mobilenetv2_training.png
│   ├── model_comparison.png
│   ├── resnet50_history.csv
│   ├── resnet50_training.png
│   ├── same_scene_pairs.csv
│   ├── sample_images.png
│   └── split_summary.csv
│
├── scripts/
│   ├── audit_dataset.py
│   ├── evaluate_models.py
│   ├── prepare_dataset.py
│   ├── train_mobilenetv2.py
│   └── train_resnet50.py
│
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── inference.py
│   ├── models.py
│   ├── preprocessing.py
│   ├── training.py
│   └── ui.py
│
└── docs/
    └── screenshots/
        ├── klasifikasi.png
        ├── perbandingan.png
        ├── tentang_proyek.png
        └── dataset_explorer.png
```

### Penjelasan Direktori

| Direktori/File | Fungsi |
|---|---|
| `app.py` | Entry point aplikasi Streamlit |
| `README.md` | Dokumentasi utama proyek |
| `pyproject.toml` | Konfigurasi proyek dan dependensi PDM |
| `datasets/` | Penyimpanan dataset |
| `models/` | Checkpoint model hasil training |
| `notebooks/` | Notebook eksperimen |
| `results/` | Hasil audit, evaluasi, dan visualisasi |
| `scripts/` | Script audit, preprocessing, training, dan evaluasi |
| `src/` | Modul utama aplikasi dan model |
| `docs/screenshots/` | Dokumentasi screenshot aplikasi |

---

## 💻 16. Installation Guide

### Persyaratan Sistem

- Python 3.12.
- PDM.
- Git.
- GPU NVIDIA disarankan untuk proses training.

### Clone Repository

Setelah repositori tersedia di GitHub, jalankan perintah berikut:

```powershell
git clone <URL_REPOSITORI_GITHUB>
cd Poultry_Health_AI
```

### Install PDM

```powershell
py -3.12 -m pip install --user pdm
```

### Atur Python Environment

```powershell
py -3.12 -m pdm use -f 3.12
```

### Install Dependencies

```powershell
py -3.12 -m pdm install
```

---

## 🚀 17. How to Run

Untuk menjalankan aplikasi Poultry Health AI secara lokal, gunakan perintah:

```powershell
py -3.12 -m pdm run streamlit run app.py
```

Setelah aplikasi berjalan, buka browser dan akses:

```text
http://localhost:8501
```

Aplikasi membutuhkan file bobot model di dalam folder `models/`.

### Menjalankan Ulang Eksperimen

Letakkan `chicken_disease.zip` yang berisi `train_data.csv` dan folder `Train` di dalam `datasets/raw/`, kemudian jalankan:

```powershell
py -3.12 -m pdm run python scripts/audit_dataset.py

py -3.12 -m pdm run python scripts/prepare_dataset.py

py -3.12 -m pdm run python scripts/train_mobilenetv2.py

py -3.12 -m pdm run python scripts/train_resnet50.py

py -3.12 -m pdm run python scripts/evaluate_models.py
```

---

## ⚠️ 18. Limitations

1. Aplikasi bukan alat diagnosis veteriner.
2. Skor softmax merupakan confidence model, bukan probabilitas klinis penyakit.
3. Dataset berasal dari wilayah tertentu di Tanzania. Performa pada kondisi kandang, kamera, dan pencahayaan lain belum diuji.
4. Accuracy pada data PCR lebih rendah dibandingkan data farm. Penyebab perbedaan ini belum diteliti lebih lanjut.
5. Beberapa kelompok gambar mirip dengan label yang bertentangan masih tersisa dan berpotensi menjadi noise.
6. Pendeteksian gambar terkait tidak sempurna sehingga kebocoran data belum dapat dipastikan sepenuhnya nol.
7. Model berpotensi mempelajari latar belakang atau kondisi pemotretan, bukan hanya karakteristik citra kotoran.
8. Belum tersedia kelas untuk gambar di luar topik. Gambar apa pun yang diunggah akan dipaksa masuk ke salah satu dari empat kelas.
9. Hasil evaluasi berasal dari satu kali pembagian dataset dengan satu seed.

---

## 📝 19. Conclusion

MobileNetV2 dan ResNet50 berhasil mencapai accuracy sekitar 97% pada test set internal.

ResNet50 memperoleh Macro F1 sedikit lebih tinggi, sedangkan MobileNetV2 memiliki ukuran model lebih ringan dan waktu inferensi lebih cepat.

Dengan mempertimbangkan keseimbangan antara performa dan efisiensi, MobileNetV2 dapat menjadi pilihan untuk implementasi yang membutuhkan model lebih ringan.

Namun, hasil penelitian ini belum membuktikan performa model pada kondisi peternakan nyata dan tidak menggantikan pemeriksaan veteriner.

---

## 📚 20. Acknowledgement

Proyek ini dikembangkan sebagai bagian dari Ujian Akhir Praktikum (UAP) mata kuliah Pembelajaran Mesin.

**Poultry Health AI**  
Ujian Akhir Praktikum Pembelajaran Mesin  
Program Studi Informatika  
Fakultas Teknik  
Universitas Muhammadiyah Malang

© 2026 Poultry Health AI. All Rights Reserved.
