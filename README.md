# 🐔 Hệ Thống Dự Báo Lượng Thức Ăn Tiêu Thụ Trong Trang Trại Gà

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Web%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![ML Stack](https://img.shields.io/badge/ML-scikit--learn%20%7C%20XGBoost%20%7C%20LightGBM%20%7C%20Optuna%20%7C%20SHAP-2A9D8F)
![Tests](https://img.shields.io/badge/Pytest-46%2F46%20Passed-22C55E)

---

## 1. Giới thiệu đề tài & Thông tin sinh viên

- **Tên đề tài:** Xây dựng hệ thống dự báo lượng thức ăn tiêu thụ trong trang trại gà (*Machine Learning Regression / Time-Series Forecasting*).
- **Học phần:** Đồ án Cơ sở 2.
- **Sinh viên thực hiện:** **Nguyễn Tuấn Kiệt** — **MSSV:** `234795` — **Lớp:** `DH23TIN05`.
- **Đơn vị:** **Trường Đại học Nam Cần Thơ — Khoa Công nghệ Thông tin**.

### Bài toán & Ý nghĩa thực tiễn
Trong chăn nuôi gà thịt công nghiệp (Ross 308, Cobb 500), thức ăn chiếm **60% – 70%** tổng chi phí sản xuất. Hệ thống ứng dụng Machine Learning kết hợp đặc trưng chuỗi thời gian và vi khí hậu chuồng nuôi để:
1. **Dự báo chính xác** lượng thức ăn tiêu thụ hằng ngày (`feed_consumption_kg`) theo tuổi gà, quy mô đàn, trọng lượng, giống gà, tỷ lệ hao hụt và thời tiết.
2. **Cảnh báo sớm stress nhiệt (THI)** theo 4 cấp độ (`<72` Bình thường, `72–<78` Stress nhẹ, `78–<84` Stress trung bình, `≥84` Nguy hiểm) kèm khuyến nghị vận hành chuồng trại.
3. **Đóng gói ứng dụng Web Demo & Desktop App trực quan (Streamlit 5 Tab)** hỗ trợ dự báo đơn lẻ theo ngày, điều phối đa chuồng `BARN_A`–`BARN_E`, lập kế hoạch cám hàng loạt theo tệp CSV 45 ngày, dự báo 7 ngày & tồn kho Silo, phân tích kinh tế/FCR, mô phỏng What-If 2D và kiểm chứng hiệu năng SHAP.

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
[Suy luận nhất quán Train-Serving, Web Demo Streamlit 5 Tab & Desktop App 1-Click (G3.3 & G4.3)]
           (src/predictor.py + app/streamlit_app.py + launch_desktop_app.py)
```

### Cấu trúc thư mục dự án

```text
Doancoso2_hethongdubaoluongthucan/
├── .streamlit/
│   └── config.toml                       # Cấu hình giao diện sáng, theme Navy/Teal & chế độ minimal
├── app/
│   └── streamlit_app.py                  # Ứng dụng Web Demo Streamlit (5 Tab nghiệp vụ hoàn chỉnh)
├── assets/
│   ├── app_icon.ico                      # Biểu tượng phần mềm Windows (nhiều kích thước 16x16 → 256x256)
│   └── app_icon.png                      # Biểu tượng PNG chất lượng cao cho giao diện ứng dụng
├── data/
│   ├── raw/                              # Dữ liệu thô ban đầu (poultry_feed_raw.csv)
│   ├── processed/                        # Dữ liệu sạch (poultry_feed_clean.csv) & đặc trưng (poultry_feed_features.csv)
│   └── sample_demo_upload.csv            # Tệp CSV mẫu 45 ngày sẵn sàng upload khi demo Tab 3
├── docs/
│   ├── Bao_Cao_Do_An_Co_So_2_234795_Du_bao_va_quan_ly_thuc_an_trong_trang_trai_ga.docx # Báo cáo Đồ án hoàn chỉnh (34 bảng, 22 hình)
│   ├── Bao_Cao_Do_An_Co_So_2_v1.docx     # Bản xuất báo cáo Word A4 tự động (21 bảng, 17 hình)
│   ├── Bao_Cao_Do_An_Co_So_2_v1.md       # Bản thảo Markdown nguồn của Báo cáo Đồ án Cơ sở 2
│   ├── Demo_HeThong_DuBaoThucAnGa.mp4    # Video Demo Full HD (1920x1080, 4 phút 25 giây, có lồng tiếng AI)
│   ├── Slide_Bao_Ve_Do_An_Co_So_2.pptx   # Bộ 15 Slide thuyết trình bảo vệ (16:9 + Presenter Notes)
│   ├── Slide_Thuyet_Trinh_Outline.md     # Dàn ý & lời thoại thuyết trình bảo vệ (10–12 phút)
│   ├── G1.2_algorithm_overview.md        # Tổng quan bài toán, so sánh thuật toán & công thức đánh giá
│   ├── G4.3_video_demo_script.md         # Kịch bản & lời thoại quay Video Demo 5 Tab (3–5 phút)
│   ├── G5.3_defense_qa_prep.md           # Bộ 15 câu hỏi phản biện chuyên sâu & trả lời mẫu (Q&A)
│   └── G5.3_submission_checklist.md      # Bảng kiểm gói nộp đồ án & chuẩn bị sáng hôm bảo vệ
├── logs/
│   ├── farm_history.db                   # CSDL SQLite lưu nhật ký dự báo & theo dõi trại nuôi
│   └── desktop_app_server.log            # Nhật ký khởi chạy máy chủ ngầm của Desktop App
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
│   ├── figures/                          # 17 hình 300 dpi (16 biểu đồ + 1 sơ đồ kiến trúc OOP)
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
│   └── g4_2_test_execution_log.txt       # Log kiểm thử tự động pytest (46/46 test pass)
├── scripts/                              # Công cụ xuất báo cáo, slide, video demo, kiểm chứng & đóng gói
│   ├── generate_architecture_diagram.py  # Vẽ sơ đồ kiến trúc OOP & Pipeline 300 dpi
│   ├── export_report_docx.py             # Xuất Báo cáo Word A4 chuẩn đại học (.docx)
│   ├── export_defense_slides.py          # Xuất bộ 15 Slide bảo vệ (.pptx) & dàn ý thuyết trình
│   ├── record_demo_video.py              # Tự động quay & lồng tiếng Video Demo 5 Tab (.mp4)
│   ├── verify_deliverables.py            # Kiểm chứng tự động chất lượng .docx & .pptx
│   └── package_submission.py             # Đóng gói tự động file ZIP chuẩn nộp đồ án
├── src/                                  # Mã nguồn Python hướng đối tượng (OOP)
│   ├── __init__.py
│   ├── config.py                         # ProjectConfig: đường dẫn, đặc trưng, ngưỡng vật lý & THI
│   ├── data_generator.py                 # PoultryDataGenerator: sinh dữ liệu Ross 308 & Cobb 500
│   ├── data_processor.py                 # FeedDataProcessor: làm sạch, nội suy, FE, chia tập, ColumnTransformer
│   ├── model_trainer.py                  # ModelTrainer: Baseline, G3.1 đa mô hình, G3.2 Optuna GroupKFold
│   ├── evaluator.py                      # RegressionEvaluator: RMSE/MAE/MAPE/R², G4.1 Test, G4.2 SHAP & Lỗi
│   └── predictor.py                      # FeedPredictor & FarmHistoryStore: suy luận, vận hành trại & SQLite
├── tests/
│   ├── test_data_pipeline.py             # Kiểm thử dữ liệu, chống leakage, G2.2/G2.3/G3.1/G3.2
│   ├── test_evaluator.py                 # Kiểm thử công thức chỉ số & tính toàn vẹn tập Test G4.1
│   ├── test_predictor.py                 # Kiểm thử suy luận, vận hành 5 Tab, Desktop App & THI
│   └── test_scenarios.py                 # 10 kịch bản nhập liệu mới & biên (edge cases) G4.2
├── launch_desktop_app.py                 # Trình khởi chạy Desktop App (splash screen + Edge/Chrome --app)
├── run_pipeline.py                       # Script chạy lại trọn bộ pipeline bằng 1 câu lệnh CLI
├── setup_env.bat                         # Cài đặt môi trường ảo .venv 1-click trên Windows
├── run_desktop_app.bat                   # Mở Phần mềm Desktop độc lập 1-click (ẩn cửa sổ CMD)
├── create_desktop_shortcut.bat           # Tạo shortcut "Du Bao Thuc An Trai Ga.lnk" ngoài Desktop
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

### Cách 1: Chạy như Phần mềm Desktop Windows 1-Click (Khuyên dùng)
1. Nhấp đúp **`setup_env.bat`** *(chỉ chạy lần đầu trên máy mới để cài `.venv`)*.
2. Nhấp đúp **`run_desktop_app.bat`** để mở cửa sổ **Phần mềm Desktop độc lập** (có màn hình chờ khởi động, không hiện thanh địa chỉ trình duyệt, không mở cửa sổ đen Terminal và tự tắt server khi đóng ứng dụng).
3. *(Tùy chọn)* Nhấp đúp **`create_desktop_shortcut.bat`** để tạo biểu tượng **`Du Bao Thuc An Trai Ga.lnk`** ngay ngoài màn hình Desktop Windows.
4. Hoặc nhấp đúp **`run_demo.bat`** nếu muốn mở trực tiếp trên trình duyệt tại `http://localhost:8501`.

> **Lưu ý khi clone mới từ GitHub:** Các tệp dữ liệu sinh/xử lý (`data/raw/*.csv`, `data/processed/*.csv`) và tệp mô hình nặng (`models/*.joblib`) được loại trừ trong `.gitignore`. Sau khi cài xong `.venv`, hãy chạy `.\.venv\Scripts\python.exe run_pipeline.py` (tương đương `python run_pipeline.py` khi đã kích hoạt `.venv`; có thể thêm `--trials 10` nếu muốn chạy thử nhanh trên máy mới khi chưa có `models/best_feed_model.joblib`) để tạo lại đầy đủ dữ liệu và mô hình; nếu chạy qua `run_desktop_app.bat` hoặc `run_demo.bat`, hệ thống cũng tự động kích hoạt `run_pipeline.py` khi chưa có mô hình.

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

Log thực thi tiêu biểu của giai đoạn G4.2 (`33/33 passed`) được lưu tại [`reports/g4_2_test_execution_log.txt`](reports/g4_2_test_execution_log.txt); ở phiên bản hiện tại (bao gồm cả bộ test vận hành 5 Tab và Desktop App), lệnh `pytest -v` trên đạt **`46/46 passed`**.

---

## 6. Danh mục sản phẩm bàn giao cuối cùng & Đóng gói nộp bài (G5.1 – G5.3)

| Hạng mục bàn giao | Đường dẫn tệp | Mô tả ngắn gọn |
| :--- | :--- | :--- |
| **Báo cáo Word hoàn chỉnh (Nộp)** | [`docs/Bao_Cao_Do_An_Co_So_2_234795_Du_bao_va_quan_ly_thuc_an_trong_trang_trai_ga.docx`](docs/Bao_Cao_Do_An_Co_So_2_234795_Du_bao_va_quan_ly_thuc_an_trong_trang_trai_ga.docx) | Bản báo cáo hoàn thiện (34 bảng, 22 hình) mang tên & MSSV sinh viên thực hiện |
| **Báo cáo Word xuất tự động** | [`docs/Bao_Cao_Do_An_Co_So_2_v1.docx`](docs/Bao_Cao_Do_An_Co_So_2_v1.docx) | Khổ A4, Times New Roman 13pt, Mục lục tự động TOC, 21 bảng, 17 hình 300 dpi |
| **Slide bảo vệ (15 slide)** | [`docs/Slide_Bao_Ve_Do_An_Co_So_2.pptx`](docs/Slide_Bao_Ve_Do_An_Co_So_2.pptx) | Tỷ lệ 16:9, bảng màu học thuật, tích hợp đầy đủ Presenter Notes 10–12 phút |
| **Dàn ý thuyết trình** | [`docs/Slide_Thuyet_Trinh_Outline.md`](docs/Slide_Thuyet_Trinh_Outline.md) | Phân bổ thời lượng & toàn văn lời thoại cho cả 15 slide bảo vệ |
| **Video Demo minh họa** | [`docs/Demo_HeThong_DuBaoThucAnGa.mp4`](docs/Demo_HeThong_DuBaoThucAnGa.mp4) | Video Full HD `1920×1080`, thời lượng 4 phút 25 giây, tự động quay 5 Tab + lồng tiếng AI |
| **Kịch bản quay Video Demo** | [`docs/G4.3_video_demo_script.md`](docs/G4.3_video_demo_script.md) | Kịch bản trình diễn 5 Tab Streamlit & chạy kiểm thử `46/46` trong 3–5 phút |
| **Desktop App 1-Click** | `launch_desktop_app.py`, `run_desktop_app.bat`, `create_desktop_shortcut.bat`, `assets/app_icon.ico` | Mở phần mềm dạng cửa sổ độc lập không thanh trình duyệt, không cửa sổ CMD đen |
| **Ngân hàng Q&A bảo vệ** | [`docs/G5.3_defense_qa_prep.md`](docs/G5.3_defense_qa_prep.md) | 15 câu hỏi phản biện chuyên sâu từ Hội đồng kèm trả lời theo số liệu thực |
| **Checklist nộp & bảo vệ** | [`docs/G5.3_submission_checklist.md`](docs/G5.3_submission_checklist.md) | Bảng kiểm đầy đủ trước hạn nộp `15/01/2027` và lịch trình sáng hôm bảo vệ |
| **Gói nộp nén hoàn chỉnh** | `submission/DACS2_234795_NguyenTuanKiet_Final.zip` | Xuất tự động gồm mã nguồn, dữ liệu, mô hình, báo cáo, slide, video demo (loại trừ `.venv`/cache) |

### Lệnh tái tạo báo cáo, slide, kiểm chứng và đóng gói nộp bài

```powershell
# 1. Xuất lại Báo cáo Word (.docx) và bộ 15 Slide (.pptx) sau khi chỉnh sửa nội dung
.\.venv\Scripts\python.exe scripts\export_report_docx.py
.\.venv\Scripts\python.exe scripts\export_defense_slides.py

# 2. Kiểm chứng tự động chất lượng báo cáo & slide
.\.venv\Scripts\python.exe scripts\verify_deliverables.py

# 3. Đóng gói lại gói nộp ZIP mới nhất (tự động bao gồm bản sửa mới hoặc PDF/Video nếu thêm vào docs/)
.\.venv\Scripts\python.exe scripts\package_submission.py
```
