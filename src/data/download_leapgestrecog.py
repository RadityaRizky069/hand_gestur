"""Helper pengecekan, pengunduhan (Kaggle CLI), dan ekstraksi dataset LeapGestRecog.

Penggunaan:
    1) Cek status dataset lokal dan konfigurasi Kaggle CLI:
       python src/data/download_leapgestrecog.py --mode check

    2) Unduh otomatis via Kaggle CLI (membutuhkan paket `kaggle` & `~/.kaggle/kaggle.json`):
       python src/data/download_leapgestrecog.py --mode kaggle

    3) Ekstrak arsip ZIP hasil unduhan manual dari Kaggle:
       python src/data/download_leapgestrecog.py --mode extract --zip-path "C:\\path\\archive.zip"
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

KAGGLE_SLUG = "gti-upm/leapgestrecog"
KAGGLE_URL = "https://www.kaggle.com/datasets/gti-upm/leapgestrecog"
DEFAULT_RAW_DIR = Path("data/raw/leapgestrecog")
EXPECTED_SUBJECTS = [f"{i:02d}" for i in range(10)]


@dataclass
class DatasetLocationInfo:
    """Hasil deteksi lokasi dan struktur direktori dataset LeapGestRecog."""

    raw_dir: Path
    found: bool
    dataset_root: Optional[Path] = None
    nesting_path: Optional[str] = None
    duplicate_roots: List[Path] = field(default_factory=list)
    found_subjects: List[str] = field(default_factory=list)
    missing_subjects: List[str] = field(default_factory=list)


def _is_subject_container(candidate: Path) -> bool:
    """Memeriksa apakah direktori berisi minimal satu folder subjek standar ('00'..'09') dengan subfolder kelas."""
    if not candidate.is_dir():
        return False
    matched_subjects = 0
    for subj in EXPECTED_SUBJECTS:
        subj_dir = candidate / subj
        if subj_dir.is_dir():
            has_class_dir = any(child.is_dir() for child in subj_dir.iterdir())
            if has_class_dir:
                matched_subjects += 1
    return matched_subjects >= 1


def resolve_dataset_root(raw_dir: Path | str = DEFAULT_RAW_DIR) -> DatasetLocationInfo:
    """Mendeteksi lokasi root folder subjek ('00'..'09') di dalam raw_dir.

    Menangani variasi ekstraksi umum:
    - data/raw/leapgestrecog/00/...
    - data/raw/leapgestrecog/leapGestRecog/00/...
    - data/raw/leapgestrecog/leapgestrecog/leapGestRecog/00/...

    Sekaligus mendeteksi apabila terdapat duplikasi direktori bersarang dari arsip Kaggle.
    """
    raw_path = Path(raw_dir).resolve()
    if not raw_path.exists():
        return DatasetLocationInfo(
            raw_dir=raw_path,
            found=False,
            missing_subjects=list(EXPECTED_SUBJECTS),
        )

    candidates: List[Path] = []
    # Cek kedalaman hingga 4 tingkat agar tetap cepat dan tidak menyusuri 20.000 file gambar
    queue: List[tuple[Path, int]] = [(raw_path, 0)]
    visited: set[Path] = set()
    while queue:
        current, depth = queue.pop(0)
        if current in visited or depth > 4:
            continue
        visited.add(current)

        if _is_subject_container(current):
            candidates.append(current)
            # Tetap periksa anak non-subjek (mis. folder duplikat bernama leapGestRecog)
            for child in sorted(current.iterdir()):
                if child.is_dir() and child.name not in EXPECTED_SUBJECTS:
                    queue.append((child, depth + 1))
        else:
            for child in sorted(current.iterdir()):
                if child.is_dir() and not child.name.startswith("."):
                    queue.append((child, depth + 1))

    if not candidates:
        return DatasetLocationInfo(
            raw_dir=raw_path,
            found=False,
            missing_subjects=list(EXPECTED_SUBJECTS),
        )

    # Pilih kandidat paling dangkal dengan jumlah folder subjek terbanyak
    def _rank(path: Path) -> tuple[int, int]:
        subj_count = sum(1 for s in EXPECTED_SUBJECTS if (path / s).is_dir())
        rel_depth = len(path.relative_to(raw_path).parts)
        return (-subj_count, rel_depth)

    candidates.sort(key=_rank)
    primary = candidates[0]
    duplicates = candidates[1:]

    found_subjects = [s for s in EXPECTED_SUBJECTS if (primary / s).is_dir()]
    missing_subjects = [s for s in EXPECTED_SUBJECTS if s not in found_subjects]
    rel = primary.relative_to(raw_path)
    nesting_str = "." if str(rel) == "." else rel.as_posix()

    return DatasetLocationInfo(
        raw_dir=raw_path,
        found=True,
        dataset_root=primary,
        nesting_path=nesting_str,
        duplicate_roots=duplicates,
        found_subjects=found_subjects,
        missing_subjects=missing_subjects,
    )


def check_kaggle_status() -> dict:
    """Memeriksa ketersediaan Kaggle CLI dan kredensial (kaggle.json / access_token / env)."""
    kaggle_exe = shutil.which("kaggle")
    if not kaggle_exe:
        venv_kaggle = Path(sys.executable).parent / ("kaggle.exe" if os.name == "nt" else "kaggle")
        if venv_kaggle.is_file():
            kaggle_exe = str(venv_kaggle)

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    access_token = Path.home() / ".kaggle" / "access_token"
    env_creds = bool(
        os.environ.get("KAGGLE_API_TOKEN")
        or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    )
    return {
        "kaggle_cli_available": bool(kaggle_exe),
        "kaggle_cli_path": kaggle_exe,
        "kaggle_json_exists": kaggle_json.is_file(),
        "kaggle_json_path": str(kaggle_json),
        "access_token_exists": access_token.is_file(),
        "access_token_path": str(access_token),
        "kaggle_env_vars_set": env_creds,
        "ready_for_download": bool(kaggle_exe)
        and (kaggle_json.is_file() or access_token.is_file() or env_creds),
    }


def download_via_kaggle(raw_dir: Path) -> bool:
    """Mengunduh dan mengekstrak dataset gti-upm/leapgestrecog via KaggleHub / Kaggle CLI."""
    status = check_kaggle_status()
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Prioritaskan kagglehub apabila access_token / KAGGLE_API_TOKEN digunakan
    if status["access_token_exists"] or os.environ.get("KAGGLE_API_TOKEN"):
        try:
            import kagglehub

            print(f"[INFO] Mengunduh {KAGGLE_SLUG} menggunakan kagglehub ke {raw_dir.resolve()} ...")
            downloaded_path = kagglehub.dataset_download(
                KAGGLE_SLUG,
                output_dir=str(raw_dir.resolve()),
                force_download=True,
            )
            print(f"[OK] Pengunduhan & ekstraksi via kagglehub selesai: {downloaded_path}")
            return True
        except TypeError:
            # Versi kagglehub lama tanpa parameter output_dir: unduh ke cache lalu salin
            import kagglehub

            cached_path = Path(kagglehub.dataset_download(KAGGLE_SLUG))
            print(f"[INFO] Menyalin hasil unduhan dari {cached_path} ke {raw_dir.resolve()} ...")
            shutil.copytree(cached_path, raw_dir.resolve(), dirs_exist_ok=True)
            print("[OK] Pengunduhan & penyalinan via kagglehub selesai.")
            return True
        except Exception as exc:
            print(f"[PERINGATAN] Gagal via kagglehub ({exc}), mencoba fallback Kaggle CLI...")

    if not status["ready_for_download"]:
        print("[GAGAL] Kaggle CLI belum siap untuk pengunduhan otomatis.")
        if not status["kaggle_cli_available"]:
            print("  - Paket/CLI 'kaggle' belum terpasang. Pasang dengan: pip install kaggle")
        if (
            not status["kaggle_json_exists"]
            and not status["access_token_exists"]
            and not status["kaggle_env_vars_set"]
        ):
            print(f"  - Kredensial tidak ditemukan di {status['kaggle_json_path']} maupun {status['access_token_path']}.")
            print("  - Atur KAGGLE_API_TOKEN atau simpan access_token / kaggle.json.")
        print_manual_instructions(raw_dir)
        return False

    cmd = [
        str(status["kaggle_cli_path"]),
        "datasets",
        "download",
        "-d",
        KAGGLE_SLUG,
        "-p",
        str(raw_dir),
        "--unzip",
    ]
    print(f"[INFO] Menjalankan: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(f"[GAGAL] Kaggle CLI berhenti dengan kode {result.returncode}.")
        return False

    print("[OK] Pengunduhan dan ekstraksi via Kaggle CLI selesai.")
    return True


def safe_extract_zip(zip_path: Path, raw_dir: Path) -> bool:
    """Mengekstrak arsip ZIP secara aman (mencegah Zip Slip) ke raw_dir."""
    if not zip_path.is_file():
        print(f"[GAGAL] File arsip ZIP tidak ditemukan: {zip_path}")
        return False

    raw_dir.mkdir(parents=True, exist_ok=True)
    target_root = raw_dir.resolve()

    print(f"[INFO] Mengekstrak {zip_path} ke {target_root} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        for member in members:
            dest_path = (target_root / member.filename).resolve()
            if not str(dest_path).startswith(str(target_root)):
                raise ValueError(f"Jalur arsip tidak aman terdeteksi: {member.filename}")
        zf.extractall(target_root)

    print("[OK] Ekstraksi arsip selesai.")
    return True


def print_manual_instructions(raw_dir: Path) -> None:
    """Menampilkan panduan eksplisit lokasi ekstraksi manual dataset."""
    resolved = raw_dir.resolve()
    print("\n" + "=" * 78)
    print("PANDUAN EKSTRAKSI MANUAL DATASET LEAPGESTRECOG")
    print("=" * 78)
    print(f"1. Unduh dataset resmi dari Kaggle:\n   {KAGGLE_URL}")
    print(f"2. Ekstrak arsip ZIP (umumnya 'archive.zip') ke direktori:\n   {resolved}")
    print("   Atau jalankan helper ekstraksi:")
    print(f'   python src/data/download_leapgestrecog.py --mode extract --zip-path "C:\\path\\ke\\archive.zip"')
    print("3. Pastikan struktur hasil ekstraksi berisi folder subjek 00 s.d. 09, misalnya:")
    print(f"   {resolved / 'leapGestRecog' / '00' / '01_palm' / 'frame_00_01_0001.png'}")
    print("   (Struktur langsung di dalam data/raw/leapgestrecog/00/... juga didukung otomatis.)")
    print("4. Setelah selesai, jalankan skrip EDA:")
    print("   python src/data/eda_leapgestrecog.py")
    print("=" * 78 + "\n")


def print_status_report(raw_dir: Path) -> DatasetLocationInfo:
    """Mencetak laporan status dataset lokal dan Kaggle CLI."""
    loc = resolve_dataset_root(raw_dir)
    kstatus = check_kaggle_status()

    print("=== STATUS DATASET LEAPGESTRECOG & KAGGLE CLI ===")
    print(f"Target raw_dir       : {loc.raw_dir}")
    print(f"Dataset ditemukan    : {loc.found}")
    if loc.found:
        print(f"Root subjek terdeteksi: {loc.dataset_root}")
        print(f"Path bersarang (rel) : {loc.nesting_path}")
        print(f"Subjek ditemukan ({len(loc.found_subjects)}/10): {loc.found_subjects}")
        if loc.missing_subjects:
            print(f"[PERINGATAN] Subjek belum ditemukan: {loc.missing_subjects}")
        if loc.duplicate_roots:
            print("[PERINGATAN] Terdeteksi direktori duplikat bersarang:")
            for dup in loc.duplicate_roots:
                print(f"  - {dup}")
    else:
        print("Status               : Dataset belum tersedia secara lokal.")

    print("\n--- Status Kaggle CLI ---")
    print(f"Kaggle CLI terpasang : {kstatus['kaggle_cli_available']}")
    print(f"kaggle.json tersedia : {kstatus['kaggle_json_exists']} ({kstatus['kaggle_json_path']})")
    print(f"Siap unduh otomatis  : {kstatus['ready_for_download']}")

    if not loc.found:
        print_manual_instructions(raw_dir)

    return loc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Helper pengecekan, pengunduhan, dan ekstraksi dataset LeapGestRecog."
    )
    parser.add_argument(
        "--mode",
        choices=["check", "kaggle", "extract"],
        default="check",
        help="Mode eksekusi: check (default), kaggle, atau extract.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Direktori tujuan penyimpanan dataset mentah (default: data/raw/leapgestrecog).",
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=None,
        help="Jalur file arsip ZIP hasil unduhan manual (wajib untuk --mode extract).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.mode == "check":
        loc = print_status_report(args.raw_dir)
        return 0 if loc.found else 1

    if args.mode == "kaggle":
        ok = download_via_kaggle(args.raw_dir)
        if not ok:
            return 1
        loc = print_status_report(args.raw_dir)
        return 0 if loc.found else 1

    if args.mode == "extract":
        if args.zip_path is None:
            print("[GAGAL] --zip-path wajib diisi saat menggunakan --mode extract.")
            return 2
        ok = safe_extract_zip(args.zip_path, args.raw_dir)
        if not ok:
            return 1
        loc = print_status_report(args.raw_dir)
        return 0 if loc.found else 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
