# 🐔 Hệ Thống Dự Báo Lượng Thức Ăn Tiêu Thụ Trong Trang Trại Gà

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Web%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![ML Stack](https://img.shields.io/badge/ML-scikit--learn%20%7C%20XGBoost%20%7C%20LightGBM%20%7C%20Optuna%20%7C%20SHAP-2A9D8F)
![Tests](https://img.shields.io/badge/Pytest-33%2F33%20Passed-22C55E)

---

## 1. Giới thiệu đề tài & Thông tin sinh viên

- **Tên đề tài:** Xây dựng hệ thống dự báo lượng thức ăn tiêu thụ trong trang trại gà (*Machine Learning Regression / Time-Series Forecasting*).
- **Học phần:** Đồ án Cơ sở 2.
- **Sinh viên thực hiện:** **Nguyễn Tuấn Kiệt** — **MSSV:** `234795`.

### Bài toán & Ý nghĩa thực tiễn
Trong chăn nuôi gà thịt công nghiệp (Ross 308, Cobb 500), thức ăn chiếm **60% – 70%** tổng chi phí sản xuất. Hệ thống ứng dụng Machine Learning kết hợp đặc trưng chuỗi thời gian và vi khí hậu chuồng nuôi để:
1. **Dự báo chính xác** lượng thức ăn tiêu thụ hằng ngày (`feed_consumption_kg`) theo tuổi gà, quy mô đàn, trọng lượng, giống gà, tỷ lệ hao hụt và thời tiết.
2. **Cảnh báo sớm stress nhiệt (THI)** theo 4 cấp độ (`<72` Bình thường, `72–<78` Stress nhẹ, `78–<84` Stress trung bình, `≥84` Nguy hiểm) kèm khuyến nghị vận hành chuồng trại.
3. **Đóng gói ứng dụng Web Demo trực quan (Streamlit)** hỗ trợ cả dự báo đơn lẻ theo ngày lẫn lập kế hoạch cám hàng loạt theo tệp CSV cả lứa 45 ngày.

---

## 2. Kiến trúc hệ thống & Cấu trúc thư mục

### Luồng xử lý dữ liệu & mô hình (End-to-End Pipeline)

```text
[Dữ liệu thô 1.125 dòng x 25 lứa]
        │  (src/data_generator.py — G2.1)
        ▼
[Làm sạch & Nội suy theo batch_id]  ──► 0 Missing, loại bỏ 11 outliers cảm biến/nhập liệu
        │  (src/data_processor.py — G2.2)
        ▼
[Trích xuất 10 đặc trưng mới + Chia tập theo thời gian lứa nuôi]
        │  Train: 15 lứa (675) | Val: 5 lứa (225) | Test khóa kín: 5 lứa (225) (G2.3)
        ▼
[So sánh đa mô hình (G3.1) & Tối ưu Optuna + 5-Fold GroupKFold (G3.2)]
        │  (src/model_trainer.py — Pipeline ColumnTransformer chống Data Leakage)
        ▼
[Đánh giá Tập Test độc lập (G4.1) & Giải thích SHAP + Phân tích lỗi (G4.2)]
        │  (src/evaluator.py — Test RMSE: 49,44 kg | Test MAPE: 3,30% | Test R²: 0,9942)
        ▼
[Suy luận nhất quán Train-Serving & Web Demo Streamlit 3 Tab (G3.3 & G4.3)]
           (src/predictor.py + app/streamlit_app.py)
```

### Cấu trúc thư mục dự án

```text
Doancoso2_hethongdubaoluongthucan/
├── app/
│   └── streamlit_app.py                  # Ứng dụng Web Demo Streamlit (3 Tab hoàn chỉnh)
├── data/
│   ├── raw/                              # Dữ liệu thô ban đầu (poultry_feed_raw.csv)
│   ├── processed/                        # Dữ liệu sạch (poultry_feed_clean.csv) & đặc trưng (poultry_feed_features.csv)
│   └── sample_demo_upload.csv            # Tệp CSV mẫu 45 ngày sẵn sàng upload khi demo Tab 2
├── docs/
│   ├── G1.2_algorithm_overview.md        # Tổng quan bài toán, so sánh thuật toán & công thức đánh giá
│   └── G4.3_video_demo_script.md         # Kịch bản & lời thoại quay Video Demo (3–5 phút)
├── models/
│   ├── best_feed_model.joblib            # Pipeline tốt nhất (Random Forest Optuna Tuned)
│   ├── model_metadata.json               # Siêu tham số, 19 đặc trưng, chỉ số & ngưỡng THI
│   ├── baseline_best.joblib              # Mốc chuẩn Baseline tốt nhất (G2.3)
│   ├── g3_1_best_candidate.joblib        # Ứng viên dẫn đầu Val RMSE ở G3.1
│   └── candidates/                       # Toàn bộ mô hình mặc định & đã tối ưu
├── notebooks/
│   ├── 01_EDA.ipynb                      # G2.1: Phân tích khám phá dữ liệu
│   ├── 02_preprocessing.ipynb            # G2.2: Làm sạch & kiểm chứng ColumnTransformer
│   ├── 03_feature_engineering_baseline.ipynb  # G2.3: Trích xuất đặc trưng & Baseline
│   ├── 04_model_training_comparison.ipynb     # G3.1: So sánh 5 thuật toán mặc định
│   ├── 05_hyperparameter_tuning.ipynb         # G3.2: Tối ưu Optuna & 5-Fold GroupKFold
│   ├── 06_test_evaluation.ipynb               # G4.1: Đánh giá chính thức tập Test độc lập
│   └── 07_shap_error_analysis.ipynb           # G4.2: Giải thích SHAP & phân tích lỗi dự báo
├── reports/
│   ├── figures/                          # 16 biểu đồ chất lượng cao (300 dpi) cho báo cáo
│   ├── data_split_info.json              # Phân chia cố định Train/Val/Test theo batch_id
│   ├── g2_2_cleaning_summary.json        # Báo cáo làm sạch dữ liệu
│   ├── g2_3_baseline_comparison.csv      # Bảng đối chiếu Baseline Trước/Sau FE
│   ├── g3_1_model_comparison.csv         # Bảng đối chiếu 5 mô hình mặc định
│   ├── g3_2_tuning_comparison.csv        # Bảng đối chiếu Trước/Sau Optuna
│   ├── g4_1_test_evaluation.json         # Báo cáo đa chiều tập Test độc lập
│   ├── g4_1_test_comparison.csv          # So sánh Validation vs Test của 5 mô hình
│   ├── g4_1_test_predictions.csv         # Chi tiết dự báo & sai số 225 dòng Test
│   ├── g4_2_feature_importance.csv       # Xếp hạng SHAP, Permutation & Impurity Importance
│   ├── g4_2_top_errors.csv               # Top 10 sai số tuyệt đối (kg) & Top 10 theo (%)
│   ├── g4_2_analysis_summary.json        # Tóm tắt nguyên nhân lỗi & đề xuất cải tiến
│   └── g4_2_test_execution_log.txt       # Log kiểm thử tự động pytest (33/33 pass)
├── src/                                  # Mã nguồn Python hướng đối tượng (OOP)
│   ├── __init__.py
│   ├── config.py                         # ProjectConfig: đường dẫn, đặc trưng, ngưỡng vật lý & THI
│   ├── data_generator.py                 # PoultryDataGenerator: sinh dữ liệu Ross 308 & Cobb 500
│   ├── data_processor.py                 # FeedDataProcessor: làm sạch, nội suy, FE, chia tập, ColumnTransformer
│   ├── model_trainer.py                  # ModelTrainer: Baseline, G3.1 đa mô hình, G3.2 Optuna GroupKFold
│   ├── evaluator.py                      # RegressionEvaluator: RMSE/MAE/MAPE/R², G4.1 Test, G4.2 SHAP & Lỗi
│   └── predictor.py                      # FeedPredictor: suy luận đơn lẻ/hàng loạt nhất quán Train-Serving
├── tests/
│   ├── test_data_pipeline.py             # Kiểm thử dữ liệu, chống leakage, G2.2/G2.3/G3.1/G3.2
│   ├── test_evaluator.py                 # Kiểm thử công thức chỉ số & tính toàn vẹn tập Test G4.1
│   ├── test_predictor.py                 # Kiểm thử nhất quán Train-Serving & THI
│   └── test_scenarios.py                 # 10 kịch bản nhập liệu mới & biên (edge cases) G4.2
├── run_pipeline.py                       # Script chạy lại trọn bộ pipeline bằng 1 câu lệnh CLI
├── setup_env.bat                         # Cài đặt môi trường ảo .venv 1-click trên Windows
├── run_demo.bat                          # Khởi chạy Web Demo Streamlit 1-click trên Windows
├── requirements.txt
└── README.md
```

---

## 3. Tóm tắt kết quả thực nghiệm (Từ dữ liệu thực tế trong `reports/`)

### Tiến trình cải thiện qua các giai đoạn (G2.3 → G3.1 → G3.2 → G4.1)

| Giai đoạn | Mô hình tiêu biểu | 5-Fold CV RMSE | Val RMSE (kg) | Val MAPE (%) | Test RMSE (kg) | Test MAE (kg) | Test MAPE (%) | Test R² | Dự báo âm |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **G2.3 (Trước FE)** | Ridge Regression (9 đặc trưng gốc) | — | 157,21 | 23,08% | — | — | — | — | Có |
| **G2.3 (Mốc chuỗi)** | Naive Persistence (`feed_lag_1`) | — | 72,00 | 8,54% | — | — | — | — | 0 |
| **G2.3 (Sau FE)** | Ridge Regression Baseline (19 đặc trưng) | 55,34 | 46,38 | 5,55% | 48,30 | 37,92 | 6,33% | 0,9945 | **1 (-27,82 kg)** |
| **G3.1 (Mặc định)** | XGBoost (`n=200, lr=0.05`) | 72,66 | 57,48 | 3,64% | — | — | — | — | 0 |
| **G3.1 (Mặc định)** | Random Forest (`n=200`) | 72,48 | 57,60 | 3,57% | — | — | — | — | 0 |
| **G3.2 (Tối ưu)** | XGBoost (Optuna Tuned) | **60,09** | 64,74 | 4,20% | 49,92 | 35,69 | 3,62% | 0,9941 | 0 |
| **G3.2 (Tối ưu)** | LightGBM (Optuna Tuned) | 60,34 | 70,47 | 4,25% | 53,72 | 38,75 | 3,71% | 0,9932 | 0 |
| **G3.2 & G4.1 (Chốt)** ★ | **Random Forest (Optuna Tuned)** | 69,71 | **53,09** | **3,46%** | **49,44** | **36,02** | **3,30%** | **0,9942** | **0 (Min 141,75 kg)** |

### Điểm nhấn từ đánh giá tập Test độc lập (G4.1) & Giải thích SHAP (G4.2)
- **Tổng quát hóa ổn định sang mùa đông (`BATCH_021`–`BATCH_025`):** Mô hình chốt `Random Forest (Optuna Tuned)` đạt **`Test RMSE = 49,44 kg`**, **`Test MAE = 36,02 kg`**, **`Test MAPE = 3,30%`** (thấp nhất mọi mô hình), **`Test R² = 0,9942`**, giảm `Overfit Gap` từ `34,17 → 23,69 kg` (`-30,7%`) và **100% dự báo luôn dương**.
- **Giải thích mô hình bằng SHAP:** Top 4 đặc trưng kỹ thuật (`feed_lag_1` `40,80%`, `feed_rolling_mean_3d` `36,15%`, `total_biomass_kg` `11,66%`, `weight_gain_1d` `3,31%`) đóng góp **`91,92%`** tổng giá trị SHAP; nhóm đặc trưng vi khí hậu (`temperature_c`, `optimal_temp_c`, `thi`, `temp_deviation_c`) phản ánh rõ xu hướng **SHAP âm khi stress nhiệt tăng (`THI ≥ 78`)**.
- **Phân tích lỗi dự báo:** Sai số phần trăm lớn tập trung ở `BATCH_021` (quy mô đàn `7.706–8.006` con thấp hơn biên dưới tập Train `8.781` con, `MAPE = 5,14%`) và ngày tuổi 1 (`feed_lag_1 = 0`, `MAPE = 7,96%`). Hướng cải tiến đề xuất là chuẩn hóa mục tiêu thành định mức `gram/con/ngày`.

---

## 4. Hướng dẫn cài đặt & Khởi chạy ứng dụng Demo

Yêu cầu hệ thống: **Python 3.10+** (đã kiểm thử ổn định trên Python `3.12.10`).

### Cách 1: Khởi chạy nhanh 1-Click trên Windows (Khuyến nghị)
1. Nhấp đúp **`setup_env.bat`** (chỉ cần chạy lần đầu để tự tạo `.venv` và cài đặt toàn bộ thư viện trong `requirements.txt`).
2. Nhấp đúp **`run_demo.bat`** để mở trực tiếp giao diện Web Demo Streamlit tại `http://localhost:8501`.

### Cách 2: Cài đặt thủ công trên Windows (PowerShell / CMD)

```powershell
# 1. Tạo và kích hoạt môi trường ảo .venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Nâng cấp pip và cài đặt thư viện
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Khởi chạy Web Demo Streamlit
streamlit run app/streamlit_app.py
```

> **Lưu ý PowerShell:** Nếu gặp thông báo chặn thực thi script (`ExecutionPolicy`), chạy lệnh sau cho phiên hiện tại:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process`

### Cách 3: Cài đặt trên macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

---

## 5. Hướng dẫn tái lập Pipeline & Kiểm thử tự động

### Chạy lại toàn bộ pipeline bằng 1 câu lệnh (`run_pipeline.py`)

```powershell
# Chạy nhanh toàn bộ quy trình (bỏ qua bước tìm kiếm 185 trials Optuna nếu đã có mô hình tối ưu)
.\.venv\Scripts\python.exe run_pipeline.py --skip-tuning --run-tests

# Chạy tái lập đầy đủ từ đầu đến cuối (bao gồm toàn bộ Optuna tuning)
.\.venv\Scripts\python.exe run_pipeline.py --run-tests

# Xem toàn bộ tùy chọn CLI
.\.venv\Scripts\python.exe run_pipeline.py --help
```

### Chạy toàn bộ bộ kiểm thử tự động (`pytest`)

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Log thực thi mới nhất (`33/33 passed`) được lưu tại [`reports/g4_2_test_execution_log.txt`](reports/g4_2_test_execution_log.txt).

### Tài liệu tham khảo kèm theo
- Lý thuyết bài toán, thuật toán và chỉ số hồi quy: [`docs/G1.2_algorithm_overview.md`](docs/G1.2_algorithm_overview.md)
- Kịch bản & lời thoại quay Video Demo (3–5 phút): [`docs/G4.3_video_demo_script.md`](docs/G4.3_video_demo_script.md)
- Tệp dữ liệu mẫu để upload thử Tab 2: [`data/sample_demo_upload.csv`](data/sample_demo_upload.csv)
