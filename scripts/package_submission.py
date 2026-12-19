"""Package the complete final submission archive for Đồ án Cơ sở 2 (G5.3).

Creates a single clean ZIP archive at:
    submission/DACS2_234795_NguyenTuanKiet_Final.zip

Usage:
    .\\.venv\\Scripts\\python.exe scripts\\package_submission.py

Re-run this command anytime after updating the Word report based on advisor feedback
or adding PDF/video files into docs/ to refresh the submission archive automatically.
"""

from __future__ import annotations

import os
import zipfile
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_DIR = PROJECT_ROOT / "submission"
ARCHIVE_STEM = "DACS2_234795_NguyenTuanKiet_Final"
OUTPUT_ZIP = SUBMISSION_DIR / f"{ARCHIVE_STEM}.zip"

EXCLUDED_DIRS = {
    ".venv",
    "venv",
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ipynb_checkpoints",
    "submission",
    ".vscode",
    ".idea",
}

EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".pyd", ".tmp", ".swp", ".swo", ".log"}
EXCLUDED_FILENAMES = {".DS_Store", "Thumbs.db", "desktop.ini", ".gitkeep"}

# Mandatory relative paths checked strictly before packaging
MANDATORY_FILES = [
    # Root deliverables
    "README.md",
    "requirements.txt",
    "run_pipeline.py",
    "setup_env.bat",
    "run_demo.bat",
    "launch_desktop_app.py",
    "run_desktop_app.bat",
    "create_desktop_shortcut.bat",
    ".streamlit/config.toml",
    "assets/app_icon.ico",
    "assets/app_icon.png",
    # Core OOP source & app
    "src/__init__.py",
    "src/config.py",
    "src/data_generator.py",
    "src/data_processor.py",
    "src/model_trainer.py",
    "src/evaluator.py",
    "src/predictor.py",
    "app/streamlit_app.py",
    # Datasets
    "data/raw/poultry_feed_raw.csv",
    "data/processed/poultry_feed_clean.csv",
    "data/processed/poultry_feed_features.csv",
    "data/sample_demo_upload.csv",
    # Core serialized models & metadata
    "models/best_feed_model.joblib",
    "models/model_metadata.json",
    "models/baseline_best.joblib",
    # Notebooks
    "notebooks/01_EDA.ipynb",
    "notebooks/02_preprocessing.ipynb",
    "notebooks/03_feature_engineering_baseline.ipynb",
    "notebooks/04_model_training_comparison.ipynb",
    "notebooks/05_hyperparameter_tuning.ipynb",
    "notebooks/06_test_evaluation.ipynb",
    "notebooks/07_shap_error_analysis.ipynb",
    # Tests
    "tests/test_data_pipeline.py",
    "tests/test_evaluator.py",
    "tests/test_predictor.py",
    "tests/test_scenarios.py",
    # Utility scripts
    "scripts/generate_architecture_diagram.py",
    "scripts/export_report_docx.py",
    "scripts/export_defense_slides.py",
    "scripts/verify_deliverables.py",
    "scripts/package_submission.py",
    # Docs & Final deliverables
    "docs/G1.2_algorithm_overview.md",
    "docs/G4.3_video_demo_script.md",
    "docs/Bao_Cao_Do_An_Co_So_2_v1.md",
    "docs/Bao_Cao_Do_An_Co_So_2_v1.docx",
    "docs/Slide_Bao_Ve_Do_An_Co_So_2.pptx",
    "docs/Slide_Thuyet_Trinh_Outline.md",
    "docs/G5.3_defense_qa_prep.md",
    "docs/G5.3_submission_checklist.md",
    # Core reports
    "reports/data_split_info.json",
    "reports/g2_2_cleaning_summary.json",
    "reports/g2_3_baseline_comparison.csv",
    "reports/g3_1_model_comparison.csv",
    "reports/g3_2_tuning_comparison.csv",
    "reports/g4_1_test_evaluation.json",
    "reports/g4_1_test_comparison.csv",
    "reports/g4_2_feature_importance.csv",
    "reports/g4_2_top_errors.csv",
    "reports/g4_2_analysis_summary.json",
    "reports/g4_2_test_execution_log.txt",
    "reports/figures/03_system_architecture.png",
]

RECURSIVE_DIRS = ["src", "app", "notebooks", "tests", "scripts", "docs", "reports"]
EXPLICIT_FILES = [
    "README.md",
    "requirements.txt",
    "run_pipeline.py",
    "setup_env.bat",
    "run_demo.bat",
    "launch_desktop_app.py",
    "run_desktop_app.bat",
    "create_desktop_shortcut.bat",
    ".streamlit/config.toml",
    "assets/app_icon.ico",
    "assets/app_icon.png",
    "data/raw/poultry_feed_raw.csv",
    "data/processed/poultry_feed_clean.csv",
    "data/processed/poultry_feed_features.csv",
    "data/sample_demo_upload.csv",
    "models/best_feed_model.joblib",
    "models/model_metadata.json",
    "models/baseline_best.joblib",
]


def is_excluded(path: Path) -> bool:
    """Return True if path is a temporary, cache, lock, or forbidden artifact."""
    if any(part in EXCLUDED_DIRS for part in path.parts):
        return True
    name = path.name
    if name in EXCLUDED_FILENAMES:
        return True
    # Ignore Microsoft Office temporary lock files (~$*.docx / ~$*.pptx)
    if name.startswith("~$"):
        return True
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    return False


def collect_submission_files() -> list[Path]:
    """Validate mandatory artifacts and collect sorted unique files to archive."""
    missing = [rel for rel in MANDATORY_FILES if not (PROJECT_ROOT / rel).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing mandatory submission files:\n  - " + "\n  - ".join(missing)
        )

    # Verify all 17 high-res figures exist in reports/figures/
    figures = sorted((PROJECT_ROOT / "reports" / "figures").glob("*.png"))
    if len(figures) < 17:
        raise FileNotFoundError(
            f"Expected at least 17 PNG figures in reports/figures/, found {len(figures)}."
        )

    collected: set[Path] = set()

    for rel in EXPLICIT_FILES:
        p = PROJECT_ROOT / rel
        if p.is_file() and not is_excluded(p):
            collected.add(p)

    for folder in RECURSIVE_DIRS:
        base = PROJECT_ROOT / folder
        if not base.is_dir():
            continue
        for dp, dn, fn in os.walk(base):
            dn[:] = sorted(d for d in dn if d not in EXCLUDED_DIRS)
            for fname in sorted(fn):
                fp = Path(dp) / fname
                if is_excluded(fp):
                    continue
                # In reports/, keep only .json, .csv, .txt, and figures/*.png
                if folder == "reports":
                    if fp.parent.name == "figures":
                        if fp.suffix.lower() != ".png":
                            continue
                    elif fp.suffix.lower() not in {".json", ".csv", ".txt"}:
                        continue
                collected.add(fp)

    return sorted(collected, key=lambda p: p.relative_to(PROJECT_ROOT).as_posix())


def build_submission_zip() -> Path:
    """Create and integrity-check submission/DACS2_234795_NguyenTuanKiet_Final.zip."""
    files = collect_submission_files()
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    uncompressed_bytes = 0
    folder_counts: Counter[str] = Counter()

    with zipfile.ZipFile(OUTPUT_ZIP, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in files:
            rel_posix = fp.relative_to(PROJECT_ROOT).as_posix()
            arcname = f"{ARCHIVE_STEM}/{rel_posix}"
            zf.write(fp, arcname=arcname)
            uncompressed_bytes += fp.stat().st_size
            top_group = rel_posix.split("/")[0] if "/" in rel_posix else "(root)"
            folder_counts[top_group] += 1

    # Strict post-write CRC32 & hygiene verification
    with zipfile.ZipFile(OUTPUT_ZIP, mode="r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise RuntimeError(f"ZIP CRC integrity check failed on member: {bad_member}")

        names = zf.namelist()
        forbidden_hits = [
            n
            for n in names
            if any(
                bad in n
                for bad in (
                    "/.venv/",
                    "/.git/",
                    "/__pycache__/",
                    "/.pytest_cache/",
                    "/.ipynb_checkpoints/",
                    "/submission/",
                    ".pyc",
                    "~$",
                )
            )
        ]
        if forbidden_hits:
            raise RuntimeError(f"Forbidden junk files detected inside ZIP: {forbidden_hits}")

        png_count = sum(1 for n in names if "/reports/figures/" in n and n.endswith(".png"))
        assert png_count == 17, f"Expected 17 figures inside ZIP, found {png_count}"

    zip_mb = OUTPUT_ZIP.stat().st_size / (1024 * 1024)
    raw_mb = uncompressed_bytes / (1024 * 1024)
    ratio = (1.0 - OUTPUT_ZIP.stat().st_size / max(uncompressed_bytes, 1)) * 100.0

    print("=" * 72)
    print("PACKAGED FINAL SUBMISSION ARCHIVE SUCCESSFULLY")
    print("=" * 72)
    print(f"Archive path      : {OUTPUT_ZIP}")
    print(f"Total files       : {len(files)} files (CRC32 integrity: PASS, 0 junk files)")
    print(f"Uncompressed size : {raw_mb:.2f} MB")
    print(f"Compressed ZIP    : {zip_mb:.2f} MB (saved {ratio:.1f}%)")
    print("Breakdown by folder:")
    for grp, cnt in sorted(folder_counts.items()):
        print(f"  - {grp:<12}: {cnt:>2} files")
    print("-" * 72)
    print(
        "Tip: Sau khi chỉnh sửa báo cáo Word theo góp ý GVHD hoặc thêm file .pdf / video demo\n"
        "     vào thư mục docs/, chỉ cần chạy lại lệnh sau để cập nhật gói nộp mới nhất:\n"
        "     .\\.venv\\Scripts\\python.exe scripts\\package_submission.py"
    )
    print("=" * 72)
    return OUTPUT_ZIP


if __name__ == "__main__":
    build_submission_zip()
