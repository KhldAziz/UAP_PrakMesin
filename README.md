# 🧠 NeuroScan AI
### Klasifikasi Tumor Otak dari Citra MRI Menggunakan Custom CNN dan MobileNetV2

![Python 3.12](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-86.31%25-brightgreen)

---

## 📋 Daftar Isi
- [Deskripsi Proyek](#-deskripsi-proyek)
- [Dataset](#-dataset)
- [Preprocessing](#-preprocessing)
- [Arsitektur Model](#-arsitektur-model)
- [Hasil Evaluasi](#-hasil-evaluasi)
- [Fitur Aplikasi](#-fitur-aplikasi)
- [Instalasi dan Menjalankan](#-instalasi-dan-menjalankan)
- [Struktur Proyek](#-struktur-proyek)
- [Keterbatasan dan Pengembangan](#-keterbatasan-dan-pengembangan)

---

## 🎯 Deskripsi Proyek

### Latar Belakang
MRI banyak dipakai untuk memeriksa kelainan pada otak, tetapi membaca hasilnya butuh keahlian khusus. Proyek ini mencoba melihat sejauh mana deep learning dapat mengenali jenis tumor dari citra MRI, sekaligus menampilkan area gambar yang memengaruhi keputusan model.

### Tujuan
1. Mengklasifikasikan citra MRI otak ke 4 kelas: `glioma`, `meningioma`, `notumor`, `pituitary`.
2. Membandingkan CNN yang dilatih dari nol dengan transfer learning MobileNetV2.
3. Menyediakan aplikasi web untuk mencoba model.

> ⚠️ Proyek akademik. Hasil prediksi **bukan** diagnosis medis.

### Identitas
| | |
|---|---|
| Nama | Kholid Aziz Anshori Lubis |
| NIM | 202510370110137 |
| Mata Kuliah | Pembelajaran Mesin |
| Institusi | Universitas Muhammadiyah Malang |
| Jenis Proyek | Ujian Akhir Praktikum (UAP) |
| Tema | Health |
| Tipe Data | Image |

---

## 📊 Dataset

| Atribut | Keterangan |
|---|---|
| Nama | Brain Tumor MRI Dataset |
| Sumber | [Kaggle: masoudnickparvar](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) |
| Jumlah kelas | 4 |
| Data test | 1.600 gambar (400 per kelas) |
| Total data dipakai | 7.029 gambar (train 4.614, validation 815, test 1.600) |
| Ukuran input model | 224 × 224 × 3 |

![Distribusi kelas](reports/distribusi_kelas.png)

---

## ⚙️ Preprocessing

```text
Dataset Kaggle (folder Training dan Testing)
    ↓
Buang gambar Training yang identik (MD5) dengan Testing atau sesama Training
    ↓
Bagi Training menjadi train 85% dan validation 15% (stratified, seed 42)
    ↓
Resize 224 × 224
    ↓
Augmentasi (hanya saat training)
    ↓
Normalisasi sesuai model
```

| Model | Normalisasi | Augmentasi |
|---|---|---|
| Custom CNN | Piksel ke [0, 1] | Flip horizontal, rotasi, zoom, kontras |
| MobileNetV2 | Piksel ke [-1, 1] | Flip horizontal, rotasi, zoom, kontras |

Pembuangan duplikat dilakukan untuk mengurangi **data leakage**, yaitu gambar yang sama muncul di data latih dan data uji. Ketidakseimbangan kelas ditangani dengan `class_weight`.

---

## 🏗️ Arsitektur Model

### 1. Custom CNN (baseline)
```text
Input → Augmentasi → Rescaling
  → [Conv2D → BatchNorm → ReLU → MaxPool] × 4   (32, 64, 128, 256 filter)
  → GlobalAveragePooling → Dense(128, ReLU) → Dropout(0.4)
  → Dense(4, Softmax)
```

### 2. MobileNetV2 (transfer learning)
```text
Input → Augmentasi → Rescaling → MobileNetV2 (ImageNet)
  → GlobalAveragePooling → Dropout(0.3) → Dense(4, Softmax)
```
- **Tahap 1:** backbone dibekukan, hanya classifier yang dilatih.
- **Tahap 2:** 30 layer terakhir di-fine-tune (BatchNorm tetap beku).

### 3. Ensemble
Rata-rata probabilitas Custom CNN dan MobileNetV2.

### Konfigurasi Training
| Parameter | Nilai |
|---|---|
| Optimizer | Adam (0,001; fine-tuning 0,00001) |
| Loss | Sparse Categorical Crossentropy |
| Batch size | 32 |
| Epoch maksimum | 25 (fine-tuning 10) |
| Callback | EarlyStopping (patience 5), ReduceLROnPlateau, ModelCheckpoint |

Kode lengkap: [`notebooks/training.ipynb`](notebooks/training.ipynb)

---

## 📈 Hasil Evaluasi

Diukur pada 1.600 gambar test.

| Model | Accuracy | Macro F1-Score |
|---|---:|---:|
| Custom CNN | 75,81% | 74,14% |
| **MobileNetV2** | **86,31%** | **85,97%** |
| Ensemble | 83,56% | 82,81% |

### Analisis
- **MobileNetV2 paling baik**, unggul sekitar 10,5 poin akurasi dari Custom CNN. Bobot ImageNet memberi fitur visual awal yang tidak dimiliki model yang dilatih dari nol.
- **Ensemble tidak mengungguli MobileNetV2.** Rata-rata sederhana memberi bobot yang sama pada Custom CNN yang lebih lemah.
- MobileNetV2 dipakai sebagai model default di aplikasi.

### Kurva Training
| Custom CNN | MobileNetV2 |
|---|---|
| ![Kurva CNN](reports/kurva_cnn.png) | ![Kurva MobileNetV2](reports/kurva_mobilenetv2.png) |

### Confusion Matrix
| Custom CNN | MobileNetV2 | Ensemble |
|---|---|---|
| ![CM CNN](reports/cm_custom_cnn.png) | ![CM MobileNetV2](reports/cm_mobilenetv2.png) | ![CM Ensemble](reports/cm_ensemble.png) |

Baris menunjukkan label asli, kolom menunjukkan prediksi. Angka di diagonal adalah prediksi benar.

---

## 🎨 Fitur Aplikasi
- Unggah citra MRI (JPG/PNG).
- Pilih model: MobileNetV2, Custom CNN, atau Ensemble.
- Tampilan kelas prediksi, tingkat keyakinan, dan grafik probabilitas.
- **Grad-CAM:** heatmap area yang memengaruhi prediksi. Pada mode Ensemble, heatmap diambil dari MobileNetV2.
- Tab perbandingan metrik dan grafik model.

---

## 🚀 Instalasi dan Menjalankan

**Prasyarat:** Python 3.12 dan [PDM](https://pdm-project.org/). Clone repository ini, lalu dari folder proyek:

```bash
pdm install
pdm run streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`.

**Melatih ulang (opsional):** buka `notebooks/training.ipynb` dan jalankan semua cell. Dataset diunduh otomatis dari Kaggle lewat `kagglehub`.

---

## 🌐 Live Demo

🚀 **[Buka NeuroScan AI](https://neuroscan-ai-health.streamlit.app/)**

---

## 📁 Struktur Proyek
```text
├── .streamlit/config.toml   # tema aplikasi
├── models/                  # cnn.keras, mobilenetv2.keras, classes.json, metrics.json
├── notebooks/training.ipynb # preprocessing, training, evaluasi
├── reports/                 # grafik hasil
├── app.py                   # aplikasi Streamlit
├── pyproject.toml           # dependensi (PDM)
├── requirements.txt         # dependensi untuk deployment
└── README.md
```

---

## 🔮 Keterbatasan dan Pengembangan
**Keterbatasan**
- Hanya diuji pada satu dataset publik, belum pada data klinis lain.
- Pengecekan duplikat hanya menangkap file yang identik, bukan gambar yang sekadar mirip.
- Gambar non-MRI tetap akan dipaksa masuk ke salah satu dari 4 kelas.

**Pengembangan**
- Mencoba backbone lain (EfficientNet, ResNet50).
- Ensemble berbobot.
- Deteksi input yang bukan citra MRI.

---

## 📚 Referensi
- [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- Sandler et al. (2018), [MobileNetV2](https://arxiv.org/abs/1801.04381)
- Selvaraju et al. (2017), [Grad-CAM](https://arxiv.org/abs/1610.02391)
- [TensorFlow](https://www.tensorflow.org/) dan [Streamlit](https://docs.streamlit.io/)
