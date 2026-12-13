# Real-Time Hand Gesture Recognition Menggunakan CNN (PyTorch)

Proyek pengembangan sistem pengenalan gesture tangan secara *real-time* menggunakan **Convolutional Neural Network (CNN)** pada ekosistem **PyTorch**, dengan dataset awal **LeapGestRecog** (GTI-UPM, Kaggle: `gti-upm/leapgestrecog`).

> **Status Proyek Saat Ini:** Tahap 2 — Inisialisasi Struktur Proyek (PyTorch) & Exploratory Data Analysis (EDA).  
> Kode arsitektur model CNN, *training loop*, dan aplikasi webcam belum diimplementasikan pada tahap ini sesuai rencana bertahap pada [docs/01_Analisis_Proyek_LeapGestRecog.txt](docs/01_Analisis_Proyek_LeapGestRecog.txt).

---

## Struktur Direktori Proyek

```text
.
├── configs/                        # File konfigurasi YAML (EDA, eksperimen, inferensi)
├── data/                           # Penyimpanan dataset (diabaikan oleh Git)
│   ├── raw/
│   │   ├── leapgestrecog/          # Lokasi ekstraksi dataset LeapGestRecog dari Kaggle
│   │   └── webcam_rgb/             # Lokasi dataset webcam RGB (Tahap 6)
│   ├── interim/                    # Data antara hasil ekstraksi ROI
│   ├── processed/                  # Data terproses siap latih
│   └── splits/                     # Manifest pemisahan berbasis subjek (Tahap 3)
├── docs/                           # Dokumen analisis, perencanaan, dan ringkasan progres
├── models/                         # Checkpoint bobot dan model teroptimasi (diabaikan Git)
│   ├── checkpoints/
│   └── exported/
├── notebooks/                      # Notebook interaktif untuk EDA dan analisis kesalahan
│   └── 01_eda_leapgestrecog.ipynb
├── reports/                        # Hasil visualisasi dan metrik terstruktur
│   ├── figures/
│   └── metrics/
├── src/                            # Kode sumber modular
│   ├── data/                       # Skrip unduh/ekstrak & EDA LeapGestRecog
│   ├── models/                     # Arsitektur CNN (Tahap 4)
│   ├── training/                   # Pelatihan & evaluasi (Tahap 5)
│   ├── inference/                  # Aplikasi real-time webcam (Tahap 8)
│   └── utils/                      # Utilitas umum
├── tests/                          # Pengujian otomatis (unit test)
├── requirements.txt                # Dependensi Python (ekosistem PyTorch)
├── .gitignore
└── README.md
```

---

## Panduan Setup Environment (Windows / PowerShell)

1. Buat dan aktifkan *virtual environment* Python 3.10+:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Pasang PyTorch dengan dukungan GPU CUDA (disarankan untuk GPU NVIDIA seperti RTX 4050):
   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   ```
   *(Jika hanya menggunakan CPU, gunakan `pip install torch torchvision`.)*
3. Pasang seluruh dependensi proyek:
   ```powershell
   pip install -r requirements.txt
   ```
4. Verifikasi PyTorch dan CUDA:
   ```powershell
   python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
   ```

---

## Persiapan Dataset LeapGestRecog

- Sumber resmi: https://www.kaggle.com/datasets/gti-upm/leapgestrecog
- Lokasi target ekstraksi lokal: `data/raw/leapgestrecog/`

### Opsi A — Otomatis (Bila Kaggle CLI & `kaggle.json` Sudah Terkonfigurasi)
```powershell
python src/data/download_leapgestrecog.py --mode kaggle
```

### Opsi B — Ekstrak Manual dari Arsip ZIP Unduhan Kaggle
1. Unduh arsip dataset (`archive.zip`) dari halaman Kaggle `gti-upm/leapgestrecog`.
2. Jalankan skrip helper untuk mengekstrak dan memverifikasi struktur folder:
   ```powershell
   python src/data/download_leapgestrecog.py --mode extract --zip-path "C:\Path\Ke\archive.zip"
   ```
   Atau ekstrak secara manual ke `data/raw/leapgestrecog/` hingga folder subjek `00` s.d. `09` berada di bawah `data/raw/leapgestrecog/leapGestRecog/` (atau langsung di `data/raw/leapgestrecog/`).

---

## Menjalankan Exploratory Data Analysis (EDA)

Setelah dataset tersedia secara lokal, jalankan skrip EDA empiris:
```powershell
python src/data/eda_leapgestrecog.py
```

Hasil EDA akan disimpan secara otomatis ke:
- Visualisasi: `reports/figures/`
- Ringkasan statistik terstruktur: `reports/metrics/eda_summary.json`

Untuk eksplorasi interaktif, buka `notebooks/01_eda_leapgestrecog.ipynb` menggunakan Jupyter Notebook atau VS Code.

---

## Dokumen Tahap Pengembangan

- `docs/01_Analisis_Proyek_LeapGestRecog.pdf` & `.txt` — Analisis dataset dan perencanaan proyek (Tahap 1).
- `docs/02_Ringkasan_Tahap2_Setup_dan_EDA.txt` — Ringkasan progres inisialisasi proyek, cek environment, dan status EDA (Tahap 2).
