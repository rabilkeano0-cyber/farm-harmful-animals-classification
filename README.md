
# Klasifikasi Hewan Ternak dan Satwa Pengganggu Peternakan

## Deskripsi Proyek
Proyek ini merupakan implementasi Deep Learning untuk mengklasifikasikan gambar hewan ternak dan satwa pengganggu peternakan menggunakan dua arsitektur Convolutional Neural Network (CNN), yaitu MobileNetV2 dan ResNet50.

Penelitian ini menggunakan metode Transfer Learning dengan dataset Farm Harmful Animals Dataset yang terdiri dari 15 kelas hewan.

## Tujuan
1. Membangun model klasifikasi gambar menggunakan MobileNetV2.
2. Membangun model klasifikasi gambar menggunakan ResNet50.
3. Membandingkan performa kedua model berdasarkan hasil evaluasi.
4. Mengimplementasikan model ke dalam aplikasi web menggunakan Streamlit.

## Dataset
Dataset yang digunakan: [Farm Harmful Animals Dataset](https://www.kaggle.com/datasets/muzammilaliveltech/farm-harmful-animals-dataset)

Jumlah keseluruhan data: **9.084 gambar**

Pembagian dataset:
- Training: 7.262 gambar
- Validation: 923 gambar
- Testing: 899 gambar

Jumlah kelas: **15 kelas**

Daftar kelas:
1. Armadilles
2. Bear
3. Birds
4. Cow
5. Crocodile
6. Deer
7. Elephant
8. Goat
9. Horse
10. Jaguar
11. Monkey
12. Rabbit
13. Skunk
14. Tiger
15. Wild Boar

## Model Deep Learning

### 1. MobileNetV2
MobileNetV2 merupakan arsitektur CNN yang dirancang agar memiliki komputasi lebih ringan dan efisien.

### 2. ResNet50
ResNet50 merupakan arsitektur CNN dengan 50 lapisan yang menggunakan residual learning untuk membantu proses pelatihan jaringan yang lebih dalam.

Kedua model menggunakan pendekatan Transfer Learning untuk melakukan klasifikasi 15 kelas hewan.

## Hasil Evaluasi

### ResNet50
Berdasarkan pengujian terhadap 899 gambar data testing, diperoleh hasil:

| Metrik | Hasil |
|---|---:|
| Accuracy | 96% |
| Macro Precision | 96% |
| Macro Recall | 96% |
| Macro F1-Score | 96% |
| Weighted F1-Score | 96% |

### MobileNetV2
Hasil evaluasi MobileNetV2 akan dicantumkan setelah hasil pengujian model dimasukkan.

## Implementasi Aplikasi
Aplikasi dibuat menggunakan Streamlit dan menyediakan fitur:
- Upload gambar hewan.
- Memilih model MobileNetV2.
- Memilih model ResNet50.
- Membandingkan hasil prediksi kedua model.
- Menampilkan hasil prediksi dan tiga kelas dengan probabilitas tertinggi.

## Teknologi yang Digunakan
- Python
- TensorFlow
- Keras
- Streamlit
- NumPy
- Pandas
- Scikit-learn
- Pillow
- Google Colab

## Cara Menjalankan Proyek

### 1. Clone Repository
```bash
git clone https://github.com/rabilkeano0-cyber/farm-harmful-animals-classification.git
```

### 2. Masuk ke Folder Proyek
```bash
cd farm-harmful-animals-classification
```

### 3. Install Library
```bash
pip install -r requirements.txt
```

### 4. Siapkan Model
Buat folder `models` dan letakkan file model hasil training di dalamnya.

### 5. Jalankan Aplikasi
```bash
streamlit run app.py
```

## Repository
GitHub: https://github.com/rabilkeano0-cyber/farm-harmful-animals-classification

## Pengembang
**Rabil**

Program Studi Informatika
