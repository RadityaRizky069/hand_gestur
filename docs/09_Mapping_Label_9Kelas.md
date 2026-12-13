# Dokumentasi Sumber Label Tunggal (9 Kelas — Tanpa `10_down`)

Seluruh pipeline proyek (dataset split, training, evaluasi, inferensi real-time, UI sidebar, dan media controller) menggunakan **satu sumber konfigurasi tunggal**: `configs/labels_9class.yaml` yang divalidasi oleh `src/utils/labels.py`.

Kelas `10_down` telah **dihapus dari seluruh pipeline** (file mentah asli di `data/raw/leapgestrecog/` tetap aman dan tidak dihapus permanen).

## Tabel Pemetaan Kanonik 9 Kelas

| Index (`class_id`) | Nama Kelas (`class_name`) | Deskripsi Gesture | Aksi Media Controller | Mode | Virtual Key / Aksi |
| :---: | :--- | :--- | :--- | :---: | :--- |
| `0` | `01_palm` | Telapak Terbuka | `PAUSE / PLAY` | Discrete (1,5s) | `VK_MEDIA_PLAY_PAUSE` |
| `1` | `02_l` | Bentuk Huruf L | `VOLUME UP` | Continuous (0,25s) | `VK_VOLUME_UP` |
| `2` | `03_fist` | Kepalan Tangan | `MUTE / UNMUTE` | Discrete (1,5s) | `VK_VOLUME_MUTE` |
| `3` | `04_fist_moved` | Kepalan Bergerak | `PREVIOUS VIDEO` | Discrete (1,5s) | `VK_MEDIA_PREV_TRACK` |
| `4` | `05_thumb` | Jempol | `PLAY / RESUME` | Discrete (1,5s) | `VK_MEDIA_PLAY_PAUSE` |
| `5` | `06_index` | Jari Telunjuk | `SEEK +5s / NEXT` | Discrete (1,5s) | `VK_RIGHT` (Brave) / `VK_MEDIA_NEXT_TRACK` |
| `6` | `07_ok` | Simbol OK | `VOLUME DOWN` | Continuous (0,25s) | `VK_VOLUME_DOWN` |
| `7` | `08_palm_moved` | Telapak Bergerak | `NEXT VIDEO` | Discrete (1,5s) | `VK_MEDIA_NEXT_TRACK` |
| `8` | `09_c` | Bentuk Huruf C | `SCREENSHOT` | Discrete (1,5s) | Async `PIL.ImageGrab` |

## Mekanisme Validasi Konsistensi
- `src/utils/labels.py::validate_class_names()` dipanggil saat training (`train_kaggle_zeroshot.py`) dan saat memuat checkpoint di webcam (`realtime_webcam.py`).
- Jika checkpoint atau konfigurasi masih mengandung `10_down` atau urutan kelas berbeda dari indeks `0..8`, sistem langsung melempar `ValueError` (fail-fast).
- Status `UNKNOWN` ditampilkan bila tangan terdeteksi namun skor probabilitas di bawah `calibrated_confidence_threshold` (dikalibrasi pada `val.csv`), sehingga media controller tidak menerima sinyal palsu.
