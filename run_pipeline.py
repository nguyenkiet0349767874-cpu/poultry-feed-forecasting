"""One-command end-to-end pipeline runner for the Chicken Feed Consumption Forecasting project."""

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Optional

from src.config import ProjectConfig
from src.data_generator import PoultryDataGenerator
from src.data_processor import FeedDataProcessor
from src.evaluator import RegressionEvaluator
from src.model_trainer import ModelTrainer
from src.predictor import FeedPredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Chạy lại toàn bộ pipeline dự báo lượng thức ăn tiêu thụ trang trại gà "
            "(G2.1 Sinh dữ liệu -> G2.2 Làm sạch -> G2.3 Đặc trưng & Baseline -> "
            "G3.1 Đa mô hình -> G3.2 Optuna -> G4.1 Đánh giá Test -> G4.2 SHAP & Lỗi)."
        )
    )
    parser.add_argument(
        "--skip-data-gen",
        action="store_true",
        help="Bỏ qua bước sinh lại data/raw/poultry_feed_raw.csv nếu tệp đã tồn tại.",
    )
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Bỏ qua bước tinh chỉnh Optuna G3.2 nếu models/best_feed_model.joblib đã tồn tại (chạy nhanh).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help="Ghi đè số lượng trials Optuna cho mỗi mô hình (ví dụ --trials 15 để chạy nhanh hơn).",
    )
    parser.add_argument(
        "--run-tests",
        action="store_true",
        help="Chạy thêm toàn bộ bộ kiểm thử pytest sau khi hoàn tất pipeline.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = ProjectConfig()
    t_start = time.perf_counter()

    print("=" * 72)
    print("HỆ THỐNG DỰ BÁO LƯỢNG THỨC ĂN TIÊU THỤ TRANG TRẠI GÀ — END-TO-END PIPELINE")
    print("=" * 72)

    # Step 1: Data Generation (G2.1)
    if args.skip_data_gen and cfg.raw_data_path.exists():
        print(f"[1/6] Bỏ qua sinh dữ liệu — dùng lại {cfg.raw_data_path}")
    else:
        print("[1/6] Sinh dữ liệu mô phỏng Ross 308 / Cobb 500 (G2.1)...")
        raw_df = PoultryDataGenerator(cfg).generate_dataset()
        print(f"      -> Đã xuất {cfg.raw_data_path.name}: {raw_df.shape}")

    # Step 2: Cleaning Pipeline (G2.2)
    processor = FeedDataProcessor(cfg)
    print("[2/6] Làm sạch ngoại lai & nội suy theo từng lứa (G2.2)...")
    clean_df, clean_report = processor.run_cleaning_pipeline()
    print(
        f"      -> Đã xuất {cfg.clean_data_path.name}: {clean_df.shape} | "
        f"Outliers xử lý: {clean_report['total_outliers_detected']} | "
        f"Missing còn lại: {sum(clean_report['missing_after_per_column'].values())}"
    )

    # Step 3: Feature Engineering & Chronological Batch Split (G2.3)
    print("[3/6] Trích xuất 10 đặc trưng nghiệp vụ/chuỗi thời gian & chia tập cố định (G2.3)...")
    featured_df, split_info = processor.run_feature_engineering_pipeline()
    print(
        f"      -> Đã xuất {cfg.features_data_path.name}: {featured_df.shape} | "
        f"Train={split_info['train']['num_rows']}, Val={split_info['val']['num_rows']}, "
        f"Test(khóa)={split_info['test']['num_rows']}"
    )

    # Step 4: Baseline (G2.3) & 5-Model Comparison (G3.1)
    trainer = ModelTrainer(cfg)
    print("[4/6] Huấn luyện mốc Baseline (G2.3) & so sánh 5 mô hình mặc định (G3.1)...")
    _, baseline_payload, _ = trainer.run_baseline_benchmark(featured_df)
    _, g3_1_payload, _ = trainer.run_model_comparison()
    print(
        f"      -> Baseline tốt nhất: {baseline_payload['best_baseline_by_val_rmse']} | "
        f"G3.1 dẫn đầu Val RMSE: {g3_1_payload['best_candidate_by_val_rmse']}"
    )

    # Step 5: Hyperparameter Tuning with Optuna & 5-fold GroupKFold (G3.2)
    if args.skip_tuning and cfg.best_model_path.exists() and cfg.model_metadata_path.exists():
        print(f"[5/6] Bỏ qua Optuna tuning (--skip-tuning) — dùng mô hình đã tối ưu tại {cfg.best_model_path.name}")
    else:
        trials_override: Optional[Dict[str, int]] = None
        if args.trials is not None:
            trials_override = {
                "xgboost": args.trials,
                "lightgbm": args.trials,
                "random_forest": args.trials,
                "ridge": args.trials,
            }
        print("[5/6] Tinh chỉnh siêu tham số Optuna + 5-Fold GroupKFold (G3.2)...")
        _, tuning_payload, _ = trainer.run_hyperparameter_tuning(trials_config=trials_override)
        print(f"      -> Mô hình tốt nhất sau tối ưu: {tuning_payload['best_model_name']}")

    # Step 6: Locked Test Evaluation (G4.1), SHAP & Error Analysis (G4.2), Demo Sample CSV
    evaluator = RegressionEvaluator()
    print("[6/6] Đánh giá tập Test độc lập (G4.1) & Phân tích SHAP / Lỗi (G4.2)...")
    test_report, _, _ = evaluator.run_test_evaluation(config=cfg)
    evaluator.run_shap_and_error_analysis(config=cfg)
    test_sum = test_report["test_summary"]
    print(
        f"      -> Kết quả Test ({test_sum['num_samples']} dòng): "
        f"RMSE={test_sum['rmse']:.2f} kg | MAE={test_sum['mae']:.2f} kg | "
        f"MAPE={test_sum['mape']:.2f}% | R²={test_sum['r2']:.4f}"
    )

    sample_path = Path(cfg.root_dir) / "data" / "sample_demo_upload.csv"
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    FeedPredictor.create_sample_batch_df().to_csv(sample_path, index=False)
    print(f"      -> Đã cập nhật tệp dữ liệu demo upload: {sample_path}")

    if args.run_tests:
        print("\n[+] Đang chạy bộ kiểm thử tự động pytest -v...")
        proc = subprocess.run([sys.executable, "-m", "pytest", "-v"], check=False)
        if proc.returncode != 0:
            print(f"[LỖI] pytest kết thúc với mã lỗi {proc.returncode}.")
            return proc.returncode

    elapsed = time.perf_counter() - t_start
    print("=" * 72)
    print(f"HOÀN TẤT TOÀN BỘ PIPELINE TRONG {elapsed:.2f} GIÂY!")
    print("Chạy ứng dụng Web Demo bằng lệnh: streamlit run app/streamlit_app.py (hoặc run_demo.bat)")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
