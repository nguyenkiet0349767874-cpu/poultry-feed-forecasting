# Hệ Thống Dự Báo Lượng Thức Ăn Tiêu Thụ Trong Trang Trại Gà

Đồ án Cơ sở 2 — Ứng dụng Machine Learning (Regression & Time-Series Forecasting) để dự báo lượng thức ăn tiêu thụ hằng ngày (`feed_consumption_kg`) cho trang trại chăn nuôi gà.

---

## 1. Giới thiệu đề tài

Trong chăn nuôi gà công nghiệp, chi phí thức ăn thường chiếm **60% – 70%** tổng chi phí sản xuất. Việc ước tính cảm tính dễ dẫn đến hai hệ quả:
- **Thiếu thức ăn:** Ảnh hưởng trực tiếp đến tốc độ tăng trưởng, tỷ lệ đồng đều và sức khỏe đàn gà.
- **Dư thừa / tồn kho quá lâu:** Gây lãng phí chi phí vốn, tăng nguy cơ ẩm mốc và suy giảm chất lượng cám.

Đề tài xây dựng một quy trình Khoa học Dữ liệu hoàn chỉnh (từ tiền xử lý dữ liệu, trích xuất đặc trưng, huấn luyện và tinh chỉnh các mô hình hồi quy/chuỗi thời gian, giải thích mô hình bằng SHAP) và đóng gói thành ứng dụng trực quan với **Streamlit** nhằm hỗ trợ người quản lý trại dự báo chính xác lượng thức ăn tiêu thụ hằng ngày.

---

## 2. Mục tiêu dự án

- **Phân tích dữ liệu (EDA):** Khám phá mối quan hệ giữa lượng thức ăn tiêu thụ hằng ngày (`feed_consumption_kg`) với các yếu tố sinh học và môi trường (`age_days`, `flock_size`, `avg_weight_kg`, `temperature_c`, `humidity_pct`, `breed`, `mortality_rate`).
- **Xây dựng pipeline ML hướng đối tượng:** Chuẩn hóa quy trình xử lý dữ liệu, tạo đặc trưng chuỗi thời gian (lag/rolling features, chỉ số nhiệt ẩm THI), huấn luyện và đánh giá mô hình không rò rỉ dữ liệu (data leakage).
- **So sánh & tối ưu mô hình:** Đối chiếu Baseline (`Ridge`) với các mô hình phi tuyến (`Random Forest`, `XGBoost`, `LightGBM`) bằng các chỉ số **RMSE, MAE, MAPE, R²** và tối ưu siêu tham số với **Optuna**.
- **Giải thích & triển khai:** Phân tích mức độ đóng góp của từng đặc trưng với **SHAP** và xây dựng giao diện web **Streamlit** phục vụ dự báo thực tế.

---

## 3. Cấu trúc thư mục

```text
Doancoso2_hethongdubaoluongthucan/
├── app/
│   └── streamlit_app.py             # Giao diện ứng dụng web Streamlit
├── data/
│   ├── raw/                         # Dữ liệu thô ban đầu (không đưa lên Git)
│   └── processed/                   # Dữ liệu đã làm sạch và tạo đặc trưng
├── docs/
│   └── G1.2_algorithm_overview.md   # Tài liệu tổng quan bài toán & lý thuyết thuật toán
├── models/                          # Lưu trữ các mô hình đã huấn luyện (.joblib)
├── notebooks/                       # Jupyter Notebooks cho EDA và thử nghiệm mô hình
├── reports/
│   └── figures/                     # Biểu đồ phân tích dữ liệu, SHAP và kết quả đánh giá
├── src/                             # Mã nguồn Python hướng đối tượng (OOP)
│   ├── __init__.py
│   ├── config.py                    # Cấu hình đường dẫn và danh sách đặc trưng (ProjectConfig)
│   ├── data_processor.py            # Tiền xử lý, tạo đặc trưng, chia tập thời gian (FeedDataProcessor)
│   ├── evaluator.py                 # Tính toán và so sánh RMSE, MAE, MAPE, R² (RegressionEvaluator)
│   ├── model_trainer.py             # Huấn luyện, đánh giá và lưu/tải mô hình (ModelTrainer)
│   └── predictor.py                 # Tải mô hình và suy luận dự báo (FeedPredictor)
├── tests/
│   ├── __init__.py
│   └── test_evaluator.py            # Kiểm thử đơn vị cho cấu hình và bộ chỉ số đánh giá
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 4. Hướng dẫn cài đặt môi trường ảo (`venv`)

Yêu cầu: **Python 3.10+** (đã kiểm thử với Python 3.12).

### Trên Windows (PowerShell)

```powershell
# 1. Tạo môi trường ảo .venv
python -m venv .venv

# 2. Kích hoạt môi trường ảo
.\.venv\Scripts\Activate.ps1

# 3. Nâng cấp pip và cài đặt các thư viện cần thiết
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Lưu ý:** Nếu PowerShell báo lỗi chính sách thực thi script (`ExecutionPolicy`), bạn có thể chạy lệnh sau cho phiên làm việc hiện tại:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process`

### Trên Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 5. Cách chạy dự án

Sau khi kích hoạt môi trường ảo `.venv`:

1. **Chạy kiểm thử đơn vị (Unit Tests):**
   ```powershell
   pytest -v
   ```

2. **Khởi chạy Jupyter Notebook (cho phân tích EDA & thử nghiệm):**
   ```powershell
   jupyter notebook
   ```

3. **Khởi chạy giao diện Streamlit:**
   ```powershell
   streamlit run app/streamlit_app.py
   ```

---

## 6. Tài liệu kỹ thuật

- Xem phân tích chi tiết về phát biểu bài toán, so sánh các thuật toán và công thức đánh giá hồi quy tại [`docs/G1.2_algorithm_overview.md`](docs/G1.2_algorithm_overview.md).
