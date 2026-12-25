# 🛡️ PhishGuard AI — Deteksi Email Phishing Berbasis Deep Learning

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/Transformers-BERT--Mini-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

> **Ujian Akhir Praktikum (UAP) Pembelajaran Mesin — Laboratorium Informatika, Universitas Muhammadiyah Malang (UMM)**

---

## 1. Deskripsi Proyek

### Latar Belakang
Serangan *phishing* melalui email merupakan salah satu vektor ancaman siber paling umum yang menargetkan individu maupun organisasi untuk mencuri kredensial, data finansial, atau menyebarkan *malware*. Pendekatan filter berbasis aturan (*rule-based*) tradisional sering gagal mendeteksi variasi bahasa manipulatif (*social engineering*) yang terus berkembang.

### Tujuan Pengembangan
**PhishGuard AI** adalah aplikasi web berbasis *Deep Learning* untuk mendeteksi email *phishing* secara otomatis dan *real-time* dari data teks. Proyek ini bertujuan untuk:
1. Membangun dan membandingkan **dua arsitektur Deep Learning berbeda** untuk klasifikasi teks: **BiLSTM + Self-Attention** (dilatih dari awal) dan **BERT-Mini** (*Transfer Learning* berbasis Transformer).
2. Meningkatkan performa akurasi dan kestabilan prediksi melalui teknik **Weighted Soft-Voting Ensemble**.
3. Menyediakan antarmuka web interaktif (**Streamlit**) yang dilengkapi fitur *Single Email Scan*, *Batch CSV Scan*, *Explainable Phishing Indicators* (sorotan kata pemicu urgensi & tautan mencurigakan), serta dashboard evaluasi model.

### Sumber Dataset
- **Platform:** HuggingFace Hub
- **Nama Dataset:** [`puyang2025/seven-phishing-email-datasets`](https://huggingface.co/datasets/puyang2025/seven-phishing-email-datasets) (gabungan 7 korpus email phishing publik: Enron, Ling, CEAS_08, Nazario, Nigerian Fraud, SpamAssassin, dan Phishing Email)
- **Total Data Mentah:** 203.017 baris (201.933 baris unik setelah pembersihan & deduplikasi)
- **Data yang Digunakan:** **25.000 email unik** (*stratified sampling*, memenuhi syarat minimal 20.000 data teks)
  - **Safe Email (0):** 13.397 email (53,6%)
  - **Phishing Email (1):** 11.603 email (46,4%)
- **Pembagian Data (*Stratified Split*):**
  - **Train Set (70%):** 17.500 email
  - **Validation Set (15%):** 3.750 email
  - **Test Set (15%):** 3.750 email

![Distribusi Dataset EDA](assets/eda_distribution.png)

---

## 2. Langkah-langkah Instalasi & Menjalankan Aplikasi

### A. Menggunakan `pip` (Rekomendasi)
```bash
# 1. Clone repositori
git clone https://github.com/OyenNeedHelp/phishguard-ai.git
cd phishguard-ai

# 2. (Opsional) Buat dan aktifkan virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 3. Instal dependensi
pip install -r requirements.txt

# 4. Jalankan aplikasi web Streamlit
streamlit run app.py
```

### B. Menggunakan PDM (Sesuai Modul 6)
```bash
pdm install
pdm run app
```

### C. Melatih Ulang Model dari Awal (Opsional)
Bobot model terlatih (`models/bilstm_model.pt` dan `models/bert_phishguard/`) sudah disertakan di repositori sehingga aplikasi dapat langsung dijalankan. Jika ingin mengunduh ulang dataset dan melatih ulang seluruh model:
```bash
python src/download_assets.py
python src/train_models.py
```

---

## 3. Deskripsi Model

### 1. BiLSTM + Self-Attention (`models/bilstm_model.pt`)
- **Pendekatan:** *Recurrent Neural Network* (dilatih dari awal / *training from scratch*).
- **Prapemrosesan:** *Lowercasing*, penghapusan tag HTML, normalisasi URL (`<url>`), email (`<email>`), dan angka (`<num>`), serta *Word-Level Tokenizer* (`max_vocab=20.000`, `max_len=160`).
- **Arsitektur:** Embedding (128d) → Dropout (0.3) → 2-Layer Bidirectional LSTM (128 *hidden units* × 2 arah) → **Self-Attention Pooling** → Dense (128, ReLU) → Dropout (0.3) → Output (2 kelas).
- **Total Parameter:** 3.285.635 parameter.
- **Pelatihan:** 5 Epoch, `AdamW (lr=1.5e-3)`, `CosineAnnealingLR`, *gradient clipping* (`1.0`).

### 2. BERT-Mini Transfer Learning (`models/bert_phishguard/`)
- **Pendekatan:** *Transfer Learning* (*Fine-Tuning*) menggunakan model Transformer pra-latih **`google/bert_uncased_L-4_H-256_A-4`**.
- **Prapemrosesan:** Pembersihan ringan (tag HTML & placeholder `[URL]`, `[EMAIL]`) + *WordPiece Subword Tokenizer* (`max_len=128`).
- **Arsitektur:** 4 Transformer Encoder Layers, 256 *hidden size*, 4 *Multi-Head Self-Attention heads*, dan *Sequence Classification Head*.
- **Total Parameter:** 11.171.074 parameter.
- **Pelatihan:** 3 Epoch, `AdamW (lr=5e-5, weight_decay=0.01)`, *Linear Warmup Scheduler* (10% warmup).

### 3. Weighted Soft-Voting Ensemble (Peningkatan Akurasi)
- **Strategi:** Menggabungkan probabilitas prediksi dari kedua model secara terkalibrasi:
  $$P_{\text{ensemble}} = 0.50 \cdot P_{\text{BERT-Mini}} + 0.50 \cdot P_{\text{BiLSTM}}$$
- Bobot optimal ($\alpha = 0.50$) ditentukan melalui *grid search* pada **Validation Set** (tanpa menyentuh *Test Set* agar bebas *data leakage*), menghasilkan Validation F1-Score tertinggi sebesar **97,74%**.

---

## 4. Hasil dan Analisis

### Tabel Perbandingan Performa pada Test Set (n = 3.750 Email)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | False Positive (FP) | False Negative (FN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BiLSTM + Self-Attention** | 96,96% | 96,09% | 97,42% | 96,75% | 0,9953 | 69 | 45 |
| **BERT-Mini (Transfer Learning)** | 97,41% | **97,35%** | 97,07% | 97,21% | 0,9965 | **46** | 51 |
| **Weighted Soft-Voting Ensemble** | **97,87%** | 97,27% | **98,16%** | **97,71%** | **0,9976** | 48 | **32** |

### Grafik Kurva Pelatihan (Loss & Accuracy)
![Kurva Pelatihan](assets/training_curves.png)

### Confusion Matrix (Test Set)
![Confusion Matrix](assets/confusion_matrices.png)

### Perbandingan Metrik & Kurva ROC
![Perbandingan Model dan ROC](assets/model_comparison.png)

### Analisis Kinerja Model
1. **BERT-Mini vs BiLSTM:**
   - **BERT-Mini** unggul pada **Accuracy (97,41% vs 96,96%)**, **Precision (97,35% vs 96,09%)**, dan **F1-Score (97,21% vs 96,75%)**. Berkat representasi semantik kontekstual dan tokenisasi *subword* WordPiece, BERT-Mini jauh lebih baik dalam menghindari *False Positive* (hanya 46 email aman yang salah dikira phishing, dibanding 69 pada BiLSTM).
   - **BiLSTM + Self-Attention** memiliki waktu pelatihan lebih cepat (~8,9 menit vs ~23,1 menit pada CPU) dan unggul pada **Recall (97,42% vs 97,07%)**, sehingga lebih agresif menangkap pola urutan kata khas email phishing.
2. **Dampak Soft-Voting Ensemble:**
   - Karena kedua model memiliki karakteristik kekuatan yang saling melengkapi (BiLSTM kuat di Recall, BERT-Mini kuat di Precision), penggabungan keduanya melalui *Soft-Voting Ensemble* menghasilkan performa terbaik di hampir seluruh metrik: **Accuracy 97,87%**, **Recall 98,16%**, **F1-Score 97,71%**, dan **ROC-AUC 0,9976**.
   - Jumlah *False Negative* (email phishing yang lolos sebagai aman — risiko paling berbahaya di keamanan siber) berhasil ditekan secara signifikan dari **51 (BERT)** dan **45 (BiLSTM)** menjadi hanya **32 kasus** pada Ensemble!

---

## 5. Struktur Repositori

```text
phishguard-ai/
├── .streamlit/
│   └── config.toml                   # Konfigurasi tema gelap cyber-security
├── assets/                           # Grafik EDA, Kurva Training, Confusion Matrix, ROC
├── data/
│   ├── dataset_meta.json             # Metadata sumber & statistik dataset
│   └── sample_emails.csv             # 20 sampel email untuk demo Batch Scan
├── models/
│   ├── bert_phishguard/              # Fine-tuned BERT-Mini (safetensors + tokenizer)
│   ├── bilstm_model.pt               # Bobot model BiLSTM + Self-Attention
│   ├── bilstm_vocab.json             # Kosakata tokenizer BiLSTM
│   └── evaluation_results.json       # Hasil metrik & analisis lengkap
├── notebooks/
│   └── PhishGuard_AI_Experiments.ipynb  # Notebook eksperimen lengkap
├── src/
│   ├── download_assets.py            # Pengunduh dataset & bobot pre-trained
│   ├── preprocessing.py              # Pembersihan teks, tokenizer, & indikator phishing
│   ├── models_arch.py                # Definisi arsitektur PyTorch BiLSTM + Attention
│   ├── train_models.py               # Pipeline training, evaluasi, & plotting
│   └── inference.py                  # Engine inferensi untuk aplikasi web
├── app.py                            # Aplikasi Web Streamlit PhishGuard AI
├── pyproject.toml                    # Konfigurasi proyek PDM
├── requirements.txt                  # Dependensi untuk Streamlit Community Cloud
└── README.md                         # Dokumentasi proyek
```

---

## 6. Tautan Demo Langsung & Deployment

- **Repositori GitHub:** [https://github.com/OyenNeedHelp/phishguard-ai](https://github.com/OyenNeedHelp/phishguard-ai)
- **Tautan Demo Langsung (Streamlit Community Cloud):** *(Perbarui tautan ini setelah menekan "Deploy" di [share.streamlit.io](https://share.streamlit.io/) dengan Main file path: `app.py`)*
