<div align="center">

**BỘ GIÁO DỤC VÀ ĐÀO TẠO**  
**[TÊN TRƯỜNG ĐẠI HỌC — ĐIỀN TÊN TRƯỜNG]**  
**[TÊN KHOA / VIỆN — ĐIỀN TÊN KHOA CÔNG NGHỆ THÔNG TIN]**

<br><br>

# BÁO CÁO ĐỒ ÁN CƠ SỞ 2

<br>

## ĐỀ TÀI:
## XÂY DỰNG HỆ THỐNG DỰ BÁO LƯỢNG THỨC ĂN TIÊU THỤ TRONG TRANG TRẠI GÀ

<br><br>

| | |
| :--- | :--- |
| **Giảng viên hướng dẫn:** | `[Học hàm/Học vị — Họ và tên Giảng viên hướng dẫn]` |
| **Sinh viên thực hiện:** | **Nguyễn Tuấn Kiệt** |
| **Mã số sinh viên (MSSV):** | **234795** |
| **Lớp / Ngành:** | `[Điền tên lớp / Ngành Khoa học Dữ liệu hoặc CNTT]` |
| **Thời gian thực hiện:** | **20/11/2026 – 15/01/2027** |

<br><br>

**[Địa điểm], tháng 01 năm 2027**

</div>

---

## LỜI CẢM ƠN

Trong suốt quá trình thực hiện Đồ án Cơ sở 2 với đề tài **"Xây dựng hệ thống dự báo lượng thức ăn tiêu thụ trong trang trại gà"**, em đã nhận được nhiều sự quan tâm, định hướng chuyên môn và hỗ trợ quý báu từ thầy cô, gia đình và bạn bè.

Trước hết, em xin gửi lời cảm ơn chân thành và sâu sắc đến **`[Thầy/Cô — Giảng viên hướng dẫn]`**, người đã tận tình chỉ bảo, góp ý phương pháp luận Khoa học Dữ liệu, cách thiết kế thực nghiệm chống rò rỉ dữ liệu cũng như hoàn thiện cấu trúc báo cáo học thuật này.

Em cũng xin gửi lời cảm ơn đến quý thầy cô trong `[Tên Khoa]` đã trang bị cho em nền tảng vững chắc về Học máy (Machine Learning), lập trình hướng đối tượng Python, thống kê và phân tích dữ liệu để có thể triển khai một hệ thống hoàn chỉnh từ khâu xử lý dữ liệu thô đến giao diện ứng dụng trực quan.

Mặc dù đã cố gắng hoàn thiện đề tài một cách chỉn chu và khoa học nhất, báo cáo khó tránh khỏi những hạn chế nhất định. Em rất mong nhận được ý kiến đóng góp quý báu từ quý thầy cô trong hội đồng để tiếp tục hoàn thiện hệ thống trong các nghiên cứu tiếp theo.

Xin trân trọng cảm ơn!

*Sinh viên thực hiện,*  
**Nguyễn Tuấn Kiệt**

---

## LỜI CAM ĐOAN

Em xin cam đoan rằng toàn bộ nội dung nghiên cứu, mã nguồn chương trình, các kịch bản thực nghiệm, bảng số liệu và biểu đồ trình bày trong báo cáo Đồ án Cơ sở 2 này là kết quả tự thực hiện của bản thân em dưới sự hướng dẫn của giảng viên hướng dẫn.

Mọi số liệu thực nghiệm trong báo cáo đều được trích xuất trung thực từ quá trình chạy mã nguồn và kiểm thử tự động trong kho mã nguồn của dự án; các tài liệu lý thuyết, tiêu chuẩn sinh trưởng gia cầm và thư viện mã nguồn mở tham khảo đều được trích dẫn đầy đủ và rõ ràng. Em xin chịu hoàn toàn trách nhiệm về tính trung thực của báo cáo này.

*Sinh viên thực hiện,*  
**Nguyễn Tuấn Kiệt (MSSV: 234795)**

---

## TÓM TẮT ĐỒ ÁN

Trong chăn nuôi gà thịt công nghiệp, chi phí thức ăn chiếm từ **60% đến 70%** tổng giá thành sản xuất. Việc dự báo cảm tính dễ dẫn đến thiếu hụt nguồn cám ảnh hưởng tốc độ tăng trưởng hoặc tồn kho dư thừa gây lãng phí vốn và ẩm mốc. Đề tài **"Xây dựng hệ thống dự báo lượng thức ăn tiêu thụ trong trang trại gà"** giải quyết bài toán dự báo lượng thức ăn hằng ngày (`feed_consumption_kg`) dưới góc nhìn Học máy hồi quy kết hợp đặc trưng chuỗi thời gian đa biến (*Time-Series Tabular Regression*).

Hệ thống được xây dựng theo kiến trúc lập trình hướng đối tượng (OOP) khép kín bằng ngôn ngữ Python gồm 6 giai đoạn liên hoàn: (1) mô phỏng bộ dữ liệu chuẩn sinh học bám sát bảng định mức **Ross 308** và **Cobb 500** (`1.125` bản ghi từ `25` lứa × `45` ngày nuôi, `5` chuồng, tích hợp `2,49%` giá trị khuyết thiếu ở 4 cột cảm biến và `0,98%` ngoại lai thực tế); (2) làm sạch ngoại lai bằng ngưỡng vật lý kết hợp IQR theo tuần tuổi và nội suy tuyến tính cô lập từng `batch_id` (đưa missing về `0` mà vẫn bảo toàn đủ `1.125` dòng); (3) trích xuất `10` đặc trưng nghiệp vụ và chuỗi thời gian nhân quả (gồm chỉ số stress nhiệt `thi`, độ lệch nhiệt độ `temp_deviation_c`, tổng sinh khối `total_biomass_kg`, chu kỳ mùa vụ `month_sin/cos` và các biến trễ `feed_lag_1`, `feed_rolling_mean_3d`, `weight_gain_1d` tuyệt đối không rò rỉ dữ liệu tương lai); (4) chia tập cố định theo thứ tự thời gian lứa nuôi (`15` lứa Train — `675` dòng, `5` lứa Validation — `225` dòng, `5` lứa Test khóa kín — `225` dòng) và so sánh 5 thuật toán (`Ridge`, `Random Forest`, `XGBoost`, `LightGBM`, `Gradient Boosting`); (5) tối ưu siêu tham số bằng **Optuna (TPE)** kết hợp **`GroupKFold(n_splits=5)`** nhóm theo `batch_id`; và (6) đánh giá độc lập trên tập Test, giải thích mô hình bằng **SHAP (`TreeExplainer`)**, phân tích lỗi và đóng gói thành ứng dụng web **Streamlit** 3 Tab có kiểm thử tự động **33/33 test đạt 100%**.

Kết quả thực nghiệm chứng minh giá trị vượt trội của kỹ thuật đặc trưng (giảm `Validation RMSE` của `Ridge` từ `157,21 kg` xuống `46,38 kg`, giảm `70,5%`) và tinh chỉnh siêu tham số chống quá khớp (`Random Forest` tối ưu giảm `Overfit Gap` từ `34,17 kg` xuống `23,69 kg`, giảm `30,7%`). Khi mở khóa đánh giá lần đầu trên **tập Test độc lập (`BATCH_021`–`BATCH_025`, 225 dòng mùa đông)**, mô hình chốt **`Random Forest (Optuna Tuned)`** đạt **`Test RMSE = 49,44 kg`**, **`Test MAE = 36,02 kg`**, **`Test MAPE = 3,30%`** (thấp nhất toàn bộ các mô hình đối chiếu), **`Test R² = 0,9942`** và **100% dự báo luôn dương** (`min = 141,75 kg`), khắc phục triệt để hạn chế dự báo âm (`-27,82 kg`) của hồi quy tuyến tính. Phân tích SHAP khẳng định Top 4 đặc trưng kỹ thuật đóng góp `91,92%` tổng tác động và mô hình học đúng quy luật giảm ăn khi `THI ≥ 78`.

**Từ khóa:** Dự báo lượng thức ăn gia cầm, Học máy hồi quy, Chuỗi thời gian đa biến, Random Forest, Optuna, GroupKFold, SHAP, Stress nhiệt THI, Streamlit.

---

## ABSTRACT

In industrial broiler production, feed accounts for **60% to 70%** of total operating costs. Inaccurate daily feed estimation risks either feed shortages that impair flock uniformity and weight gain, or excess inventory that increases spoilage and working-capital costs. This project, **"Building a Chicken Farm Feed Consumption Forecasting System,"** formulates daily flock feed demand (`feed_consumption_kg`) as a supervised multivariate **Time-Series Tabular Regression** problem.

An end-to-end object-oriented Python pipeline was engineered across five structured phases: (1) realistic multi-batch dataset generation calibrated to **Ross 308** and **Cobb 500** biological performance curves (`1,125` daily records across `25` batches × `45` days and `5` barns, containing controlled `2.49%` sensor/weight missingness and `0.98%` physical anomalies); (2) domain-bounded and age-week IQR outlier masking coupled with strictly batch-isolated linear interpolation (`0` remaining missing values while preserving full 45-day sequences); (3) leakage-free feature engineering producing `10` biological, thermal, and causal lag features (`thi`, `optimal_temp_c`, `temp_deviation_c`, `total_biomass_kg`, `mortality_rate_pct`, cyclical month encodings, `feed_lag_1`, `feed_rolling_mean_3d`, and `weight_gain_1d`); (4) chronological batch splitting (`15` Train / `5` Validation / `5` strictly locked Test batches) with multi-model benchmarking (`Ridge`, `Random Forest`, `XGBoost`, `LightGBM`, `Gradient Boosting`) and **Optuna** hyperparameter optimization under **5-fold `GroupKFold`**; and (5) one-time locked Test evaluation, **SHAP (`TreeExplainer`)** interpretability, root-cause error analysis, automated scenario testing (**33/33 pytest passed**), and deployment as a 3-tab **Streamlit** web application with guaranteed train-serving consistency.

On the strictly unseen **Test set (`BATCH_021`–`BATCH_025`, 225 winter records)**, the frozen **`Random Forest (Optuna Tuned)`** pipeline achieved **`Test RMSE = 49.44 kg`**, **`Test MAE = 36.02 kg`**, **`Test MAPE = 3.30%`** (lowest among all benchmarked models), and **`Test R² = 0.9942`**, with **zero negative predictions** (`min = 141.75 kg`), while reducing the train-validation overfitting gap by `30.7%`. SHAP analysis confirmed that the top four engineered features drive `91.92%` of predictive attribution and captured the physiological decline in feed intake under heat stress (`THI ≥ 78`).

**Keywords:** Broiler Feed Forecasting, Machine Learning Regression, Time-Series Features, Random Forest, Optuna, GroupKFold, SHAP, Temperature-Humidity Index (THI), Streamlit.

---

## DANH MỤC CÁC TỪ VIẾT TẮT

| Từ viết tắt | Tiếng Anh đầy đủ | Nghĩa tiếng Việt |
| :--- | :--- | :--- |
| **API** | Application Programming Interface | Giao diện lập trình ứng dụng |
| **CLI** | Command-Line Interface | Giao diện dòng lệnh |
| **CSV** | Comma-Separated Values | Định dạng tệp văn bản phân tách bằng dấu phẩy |
| **CV** | Cross-Validation | Kiểm định chéo |
| **EDA** | Exploratory Data Analysis | Phân tích khám phá dữ liệu |
| **FCR** | Feed Conversion Ratio | Hệ số chuyển đổi thức ăn |
| **FE** | Feature Engineering | Kỹ thuật trích xuất đặc trưng |
| **GBDT** | Gradient Boosted Decision Trees | Cây quyết định tăng cường độ dốc |
| **IQR** | Interquartile Range | Khoảng tứ phân vị ($Q_3 - Q_1$) |
| **JSON** | JavaScript Object Notation | Định dạng trao đổi dữ liệu bán cấu trúc |
| **KDE** | Kernel Density Estimation | Ước lượng mật độ hạt nhân |
| **KPI** | Key Performance Indicator | Chỉ số đo lường hiệu suất cốt lõi |
| **LightGBM** | Light Gradient Boosting Machine | Thuật toán cây tăng cường gọn nhẹ |
| **LSTM** | Long Short-Term Memory | Mạng nơ-ron hồi quy bộ nhớ ngắn-dài hạn |
| **MAE** | Mean Absolute Error | Sai số tuyệt đối trung bình |
| **MAPE** | Mean Absolute Percentage Error | Phần trăm sai số tuyệt đối trung bình |
| **ML** | Machine Learning | Học máy |
| **OLS** | Ordinary Least Squares | Bình phương tối thiểu thông thường |
| **OOP** | Object-Oriented Programming | Lập trình hướng đối tượng |
| **R²** | Coefficient of Determination | Hệ số xác định |
| **RF** | Random Forest | Rừng ngẫu nhiên |
| **RH** | Relative Humidity | Độ ẩm tương đối (%) |
| **RMSE** | Root Mean Squared Error | Sai số toàn phương trung bình căn bậc hai |
| **SHAP** | SHapley Additive exPlanations | Phương pháp giải thích mô hình theo giá trị Shapley |
| **THI** | Temperature-Humidity Index | Chỉ số Nhiệt – Ẩm (đánh giá stress nhiệt) |
| **TPE** | Tree-structured Parzen Estimator | Thuật toán lấy mẫu Bayes cấu trúc cây trong Optuna |
| **XGBoost** | Extreme Gradient Boosting | Thuật toán tăng cường độ dốc cực trị |

---

## DANH MỤC BẢNG BIỂU

- **Bảng 2.1:** Tham số đường cong sinh trưởng Gompertz và định mức dinh dưỡng theo giống gà
- **Bảng 2.2:** Thang phân loại chỉ số Nhiệt – Ẩm (THI) và khuyến nghị vận hành chuồng trại
- **Bảng 2.3:** So sánh lý thuyết các nhóm thuật toán hồi quy và chuỗi thời gian
- **Bảng 2.4:** Tổng hợp công thức và vai trò của 4 chỉ số đánh giá hồi quy
- **Bảng 3.1:** Mô tả cấu trúc 12 thuộc tính của tập dữ liệu thô `poultry_feed_raw.csv`
- **Bảng 3.2:** Thống kê đối chiếu Trước và Sau làm sạch dữ liệu (G2.2)
- **Bảng 3.3:** Danh sách 10 đặc trưng mới trích xuất trong bước Feature Engineering (G2.3)
- **Bảng 3.4:** Phân chia cố định Train / Validation / Test theo trình tự thời gian lứa nuôi
- **Bảng 3.5:** Kiến trúc các module phần mềm hướng đối tượng trong dự án
- **Bảng 4.1:** Hiệu năng các mô hình Baseline Trước và Sau Feature Engineering (G2.3)
- **Bảng 4.2:** So sánh hiệu năng 5 mô hình ở tham số mặc định chuẩn trên Train và Validation (G3.1)
- **Bảng 4.3:** Đối chiếu Trước (G3.1) và Sau tinh chỉnh Optuna với 5-Fold GroupKFold (G3.2)
- **Bảng 4.4:** Đối chiếu hiệu năng Validation vs Tập Test độc lập của 5 mô hình đã đóng băng (G4.1)
- **Bảng 4.5:** Phân rã độ chính xác của mô hình chính theo từng lứa Test (`BATCH_021`–`BATCH_025`)
- **Bảng 4.6:** Phân rã độ chính xác theo giống gà và 4 giai đoạn sinh trưởng trên tập Test
- **Bảng 4.7:** Xếp hạng Top 12 đặc trưng quan trọng nhất theo SHAP, Permutation và Impurity Importance (G4.2)
- **Bảng 4.8:** Top 10 mẫu sai số tuyệt đối (`kg`) và Top 10 mẫu sai số phần trăm (`%`) trên tập Test
- **Bảng 4.9:** Thống kê phân nhóm 5 nguyên nhân gây lỗi dự báo trên toàn tập Test
- **Bảng 4.10:** Tổng hợp kết quả kiểm thử 10 kịch bản nhập liệu mới và biên (`tests/test_scenarios.py`)
- **Bảng 5.1:** Đối chiếu kết quả đạt được so với 4 mục tiêu đề ra ở Chương 1

---

## DANH MỤC HÌNH ẢNH

- **Hình 3.1:** Biểu đồ Boxplot phát hiện các giá trị ngoại lai trên dữ liệu thô (`01_eda_outliers_boxplot.png`)
- **Hình 3.2:** Phân phối (Histogram + KDE) của biến mục tiêu và các đặc trưng chính (`01_eda_distribution.png`)
- **Hình 3.3:** Xu hướng tiêu thụ thức ăn theo tuổi gà giữa giống Ross 308 và Cobb 500 (`01_eda_feed_by_age.png`)
- **Hình 3.4:** Mối quan hệ giữa trọng lượng, nhiệt độ chuồng và hiện tượng stress nhiệt (`01_eda_scatter_relationships.png`)
- **Hình 3.5:** Ma trận tương quan Pearson giữa các biến số trên dữ liệu sạch EDA (`01_eda_correlation_heatmap.png`)
- **Hình 3.6:** Biến động nhiệt độ và độ ẩm chuồng nuôi theo mùa vụ năm 2024–2025 (`01_eda_seasonal_climate.png`)
- **Hình 3.7:** Biểu đồ Boxplot đối chiếu phân bố và ngoại lai Trước vs Sau làm sạch dữ liệu (`02_cleaning_before_after.png`)
- **Hình 4.1:** Hiệu năng các mô hình Baseline và tác động của Feature Engineering (`03_baseline_performance.png`)
- **Hình 4.2:** So sánh hiệu năng 5 mô hình ở tham số mặc định chuẩn G3.1 (`04_g3_1_model_comparison.png`)
- **Hình 4.3:** Hiệu quả tinh chỉnh siêu tham số bằng Optuna kết hợp 5-Fold GroupKFold (`05_g3_2_tuning_comparison.png`)
- **Hình 4.4:** Biểu đồ phân tán Thực tế vs Dự báo trên tập Test độc lập (`06_test_actual_vs_predicted.png`)
- **Hình 4.5:** Quỹ đạo lượng thức ăn Thực tế vs Dự báo cho 5 lứa Test `BATCH_021`–`BATCH_025` (`06_test_batch_trajectories.png`)
- **Hình 4.6:** Phân phối phần dư, kiểm tra phương sai và hiệu năng theo 4 giai đoạn sinh trưởng (`06_test_residuals_and_stages.png`)
- **Hình 4.7:** Giải thích mô hình bằng SHAP Bar Plot Top 12 và SHAP Beeswarm Plot (`07_shap_summary_importance.png`)
- **Hình 4.8:** Biểu đồ SHAP Dependence cho tổng sinh khối đàn, chỉ số THI và độ lệch nhiệt độ (`07_shap_dependence_analysis.png`)
- **Hình 4.9:** Phân tích nguyên nhân sai số dự báo theo quy mô đàn, tuổi gà/THI và 5 nhóm nguyên nhân (`07_error_analysis_breakdown.png`)

---

# CHƯƠNG 1: TỔNG QUAN ĐỀ TÀI

## 1.1. Đặt vấn đề và tính cấp thiết

Ngành chăn nuôi gia cầm công nghiệp đang chuyển dịch mạnh mẽ từ mô hình hộ nhỏ lẻ sang các trang trại tập trung quy mô hàng chục nghìn con mỗi chuồng nhằm đáp ứng nhu cầu thực phẩm ngày càng cao và kiểm soát an toàn sinh học. Trong cơ cấu giá thành sản xuất gà thịt thương phẩm, **chi phí thức ăn chăn nuôi luôn chiếm tỷ trọng áp đảo từ 60% đến 70% tổng chi phí vận hành một lứa nuôi**. Chỉ một sai lệch nhỏ trong kế hoạch nhập cám hoặc phân bổ khẩu phần hằng ngày cũng tác động trực tiếp đến hiệu quả kinh tế của trang trại:

- **Hệ quả của dự báo thiếu (Under-forecasting):** Gà bị thiếu cám đột ngột ở giai đoạn tăng trọng mạnh (tuần 3–6) làm sụt giảm tốc độ tăng trọng, tăng tỷ lệ phân đàn, kéo dài thời gian xuất chuồng và làm xấu Hệ số chuyển đổi thức ăn (FCR).
- **Hệ quả của dự báo dư (Over-forecasting):** Tồn kho cám quá lâu trong điều kiện khí hậu nhiệt đới nóng ẩm làm đọng vốn lưu động, gia tăng nguy cơ ẩm mốc, suy giảm giá trị dinh dưỡng và phát sinh độc tố nấm mốc (*mycotoxin*) gây hại cho đàn gà.
- **Tác động của biến động thời tiết và stress nhiệt:** Gà thịt công nghiệp cao sản (như Ross 308, Cobb 500) có tốc độ trao đổi chất rất nhanh nhưng không có tuyến mồ hôi, nên cực kỳ nhạy cảm với nhiệt độ và độ ẩm cao. Khi gặp stress nhiệt, đàn gà tự động giảm lượng thức ăn tiêu thụ từ 5% đến hơn 20% để hạn chế sinh nhiệt nội sinh. Các bảng tra định mức tĩnh truyền thống của nhà cung cấp con giống chỉ xét đến độ tuổi mà không phản ánh kịp thời biến động vi khí hậu chuồng nuôi hay tỷ lệ hao hụt thực tế.
- **Giá trị giám sát sức khỏe đàn:** Khi có một mô hình dự báo lượng ăn chuẩn theo đúng điều kiện tuổi, quy mô đàn và thời tiết hiện tại, độ chênh lệch bất thường giữa lượng ăn thực tế và giá trị dự báo trở thành chỉ báo sớm giúp kỹ thuật viên phát hiện kịp thời sự cố nguồn nước, thông gió hoặc mầm bệnh.

Từ thực tiễn trên, việc ứng dụng Học máy (Machine Learning) để xây dựng một hệ thống dự báo lượng thức ăn tiêu thụ tự động, chính xác, có khả năng giải thích nguyên nhân và tích hợp cảnh báo stress nhiệt là bài toán mang tính cấp thiết và giá trị ứng dụng cao trong chuyển đổi số nông nghiệp thông minh (*Precision Livestock Farming*).

## 1.2. Mục tiêu đề tài

Đề tài hướng tới bốn mục tiêu cụ thể:

1. **Xây dựng quy trình Khoa học Dữ liệu khép kín và chống rò rỉ dữ liệu:** Triển khai trọn vẹn chuỗi xử lý từ thu thập/mô phỏng dữ liệu chuẩn sinh học, phân tích khám phá (EDA), làm sạch ngoại lai và nội suy cô lập từng lứa nuôi, trích xuất đặc trưng nghiệp vụ/chuỗi thời gian, cho đến chia tập theo trình tự thời gian lứa nuôi (`Chronological Batch Split`) đảm bảo tuyệt đối không rò rỉ dữ liệu tương lai (*Data Leakage*).
2. **Huấn luyện, so sánh và tối ưu hóa mô hình dự báo hồi quy:** Thiết lập mốc chuẩn Baseline (`Naive Persistence`, `Linear Regression`, `Ridge Regression`), đối sánh đa mô hình phi tuyến (`Random Forest`, `XGBoost`, `LightGBM`, `Gradient Boosting`), áp dụng tối ưu siêu tham số bằng **Optuna** kết hợp kiểm định chéo **`GroupKFold(5)`** để kiểm soát Overfitting và đánh giá khách quan trên tập Test khóa kín.
3. **Giải thích tính minh bạch của mô hình & phân tích lỗi chuyên sâu:** Sử dụng giá trị **SHAP (`TreeExplainer`)** và **Permutation Importance** để kiểm chứng mô hình học đúng quy luật sinh học – vi khí hậu; phân tích định lượng các nhóm nguyên nhân gây sai số để đề xuất giải pháp cải tiến kỹ thuật.
4. **Đóng gói ứng dụng Web Demo & kiểm thử tự động:** Phát triển giao diện web tương tác bằng **Streamlit** hỗ trợ dự báo đơn lẻ (kèm cảnh báo stress nhiệt THI), dự báo hàng loạt theo tệp CSV và xem báo cáo trực quan; đảm bảo nhất quán tuyệt đối giữa huấn luyện và suy luận (*Train-Serving Consistency*) với bộ kiểm thử tự động `pytest` đạt 100%.

## 1.3. Đối tượng và phạm vi nghiên cứu

- **Đối tượng nghiên cứu:** Dữ liệu nhật ký sản xuất hằng ngày của trang trại gà thịt công nghiệp (2 giống thương phẩm phổ biến là **Ross 308** và **Cobb 500**), tập trung vào biến mục tiêu liên tục `feed_consumption_kg` (tổng lượng thức ăn tiêu thụ của một chuồng trong ngày, đơn vị `kg/ngày`).
- **Phạm vi dữ liệu:** `25` lứa nuôi trọn vẹn (`BATCH_001` đến `BATCH_025`), mỗi lứa kéo dài `45` ngày tuổi (`age_days` từ `1` đến `45`), tổng cộng `1.125` bản ghi phân bổ trên `5` chuồng nuôi (`BARN_A` đến `BARN_E`) trong giai đoạn từ `05/01/2024` đến `08/02/2025` (bao phủ trọn vẹn các mùa trong năm).
- **Phạm vi mô hình & công nghệ:** Bài toán Học có giám sát — Hồi quy trên dữ liệu bảng kết hợp đặc trưng chuỗi thời gian (*Time-Series Tabular Regression*), triển khai bằng Python theo kiến trúc lập trình hướng đối tượng (OOP) và giao diện Web Demo nội bộ bằng Streamlit. Các mô hình học sâu tuần tự quy mô lớn (như LSTM/Transformer đòi hỏi hàng chục nghìn chuỗi dài) và kết nối phần cứng cảm biến IoT thực tế được đưa vào phạm vi phân tích đối chiếu lý thuyết và định hướng mở rộng.

## 1.4. Phương pháp nghiên cứu và quy trình thực hiện

Đồ án áp dụng phương pháp nghiên cứu thực nghiệm lặp theo chuẩn quy trình CRISP-DM, chia thành **5 giai đoạn** tường minh:

1. **Giai đoạn 1 (G1 — Khởi tạo & Nền tảng lý thuyết):** Thiết kế cấu trúc thư mục chuẩn Khoa học Dữ liệu, xây dựng khung module Python OOP, thiết lập môi trường ảo `.venv`, quản lý phiên bản Git và nghiên cứu tổng quan thuật toán (`docs/G1.2_algorithm_overview.md`).
2. **Giai đoạn 2 (G2 — Dữ liệu, EDA, Tiền xử lý & Baseline):** Xây dựng bộ mô phỏng dữ liệu sinh học có kiểm soát lỗi thực tế (`G2.1`), thực hiện EDA (`01_EDA.ipynb`), thiết kế pipeline làm sạch ngoại lai và nội suy cô lập từng lứa (`G2.2`), trích xuất 10 đặc trưng nghiệp vụ/chuỗi thời gian, chia cố định Train/Val/Test và xây dựng mốc Baseline (`G2.3`).
3. **Giai đoạn 3 (G3 — Huấn luyện, Tối ưu & Web Demo):** So sánh 5 mô hình ở tham số mặc định (`G3.1`), tinh chỉnh siêu tham số bằng Optuna kết hợp 5-Fold `GroupKFold` (`G3.2`) và phát triển lớp suy luận nhất quán `FeedPredictor` cùng ứng dụng Web Demo 3 Tab bằng Streamlit (`G3.3`).
4. **Giai đoạn 4 (G4 — Đánh giá độc lập, Giải thích SHAP & Đóng gói):** Mở khóa đánh giá một lần duy nhất trên tập Test độc lập (`G4.1`), giải thích mô hình bằng SHAP + phân tích Top lỗi + kiểm thử 10 kịch bản biên (`G4.2`), đồng bộ kết quả lên Web Demo, tạo script tái lập một lệnh `run_pipeline.py`, tệp chạy nhanh `.bat` và kịch bản quay video demo (`G4.3`).
5. **Giai đoạn 5 (G5 — Tổng hợp Báo cáo):** Hoàn thiện báo cáo Đồ án Cơ sở 2 với toàn bộ bảng số liệu và 16 biểu đồ 300 dpi đối chiếu trực tiếp từ kết quả thực nghiệm.

## 1.5. Bố cục báo cáo

Ngoài phần mở đầu, tài liệu tham khảo và phụ lục, báo cáo được tổ chức thành 5 chương:
- **Chương 1 — Tổng quan đề tài:** Trình bày bối cảnh, tính cấp thiết, mục tiêu, phạm vi và quy trình nghiên cứu.
- **Chương 2 — Cơ sở lý thuyết và Công nghệ sử dụng:** Hệ thống hóa quy luật sinh trưởng gia cầm, chỉ số stress nhiệt THI, cơ sở toán học của các thuật toán Học máy, Optuna, SHAP và 4 chỉ số đánh giá hồi quy.
- **Chương 3 — Phân tích dữ liệu và Thiết kế hệ thống:** Trình bày kết quả EDA, pipeline làm sạch dữ liệu, kỹ thuật đặc trưng, chiến lược chia tập chống rò rỉ và kiến trúc phần mềm OOP cùng giao diện Streamlit.
- **Chương 4 — Thực nghiệm, Đánh giá và Kiểm thử hệ thống:** Trình bày chi tiết kết quả Baseline, so sánh đa mô hình, tối ưu Optuna, đánh giá chính thức tập Test độc lập, phân tích SHAP/lỗi dự báo và kết quả kiểm thử tự động `33/33` test.
- **Chương 5 — Kết luận và Hướng phát triển:** Tổng kết kết quả đạt được, đánh giá trung thực các hạn chế kỹ thuật và đề xuất hướng cải tiến cụ thể trong tương lai.

---

# CHƯƠNG 2: CƠ SỞ LÝ THUYẾT VÀ CÔNG NGHỆ SỬ DỤNG

## 2.1. Đặc điểm sinh trưởng và quy luật tiêu thụ thức ăn của gà thịt công nghiệp

### 2.1.1. Đường cong sinh trưởng Gompertz và nhu cầu năng lượng

Trong chăn nuôi gà thịt công nghiệp, trọng lượng cơ thể trung bình theo ngày tuổi $t$ không tăng tuyến tính mà tuân theo **đường cong sinh trưởng chữ S (Sigmoid)**, tiêu biểu là hàm **Gompertz**:

$$W(t) = W_{\infty} \cdot \exp\left(-\exp\left(-k \cdot (t - t_0)\right)\right)$$

Trong đó $W(t)$ là trọng lượng cơ thể tại ngày tuổi $t$ (g), $W_{\infty}$ là trọng lượng tiệm cận trưởng thành (g), $k$ là hằng số tốc độ sinh trưởng ($\text{ngày}^{-1}$), và $t_0$ là điểm uốn (ngày tuổi đạt tốc độ tăng trọng ngày cực đại). Nhu cầu thức ăn cơ sở mỗi ngày trên một cá thể được cấu thành từ hai thành phần sinh lý chính theo định luật trao đổi chất Kleiber: năng lượng duy trì tỷ lệ với trọng lượng chuyển hóa $(W(t)/1000)^{0.75}$ và năng lượng tích lũy mô cơ tỷ lệ với tăng trọng ngày $\Delta W(t) = W(t) - W(t-1)$:

$$F_{\text{bird}}(t) = c_m \cdot \left(\frac{W(t)}{1000}\right)^{0.75} + c_g \cdot \Delta W(t)$$

Hai giống gà thương phẩm phổ biến nhất hiện nay là **Ross 308** (Aviagen) và **Cobb 500** (Cobb-Vantress) có bộ tham số sinh trưởng khác biệt nhẹ (Cobb 500 có điểm uốn sớm hơn, trọng lượng cuối lứa nhỉnh hơn nhẹ và hiệu suất chuyển hóa cám tốt hơn, nhưng hơi nhạy cảm hơn với nhiệt độ cao), được cấu hình trong dự án như **Bảng 2.1**.

**Bảng 2.1:** Tham số đường cong sinh trưởng Gompertz và định mức dinh dưỡng theo giống gà (`src/data_generator.py`)

| Giống gà (`breed`) | $W_{\infty}$ (g) | Tốc độ $k$ ($\text{ngày}^{-1}$) | Điểm uốn $t_0$ (ngày) | Hệ số duy trì $c_m$ | Hệ số tăng trọng $c_g$ | Độ lệch ngưỡng chịu nhiệt (°C) | Tỷ lệ chết nền cả lứa (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ross 308** | 5.500 | 0,0490 | 32,3 | 56,0 | 0,72 | 0,0 | 3,4% |
| **Cobb 500** | 5.720 | 0,0505 | 31,7 | 54,5 | 0,70 | -0,5 | 3,6% |

### 2.1.2. Chỉ số stress nhiệt THI và chế độ vi khí hậu theo tuổi

Nhiệt độ lý tưởng trong chuồng gà giảm dần theo quá trình phát triển hệ thống điều nhiệt và bộ lông của gà con: bắt đầu ở mức **32,0°C** vào ngày tuổi thứ 1 (giai đoạn úm), giảm dần xuống **21,0°C** kể từ ngày tuổi 28 trở đi. Tuy nhiên, tác động nhiệt lên gia cầm không chỉ phụ thuộc nhiệt độ khô $T$ (°C) mà còn chịu sự khuếch đại mạnh từ độ ẩm tương đối $RH$ (%). Khi độ ẩm cao, gà khó thoát nhiệt qua đường hô hấp (thở gấp), làm stress nhiệt trầm trọng hơn. Để lượng hóa tác động tổ hợp này, nghiên cứu sử dụng **Chỉ số Nhiệt – Ẩm (Temperature-Humidity Index — THI)**:

$$\text{THI} = 0.8 \cdot T + \frac{RH}{100} \cdot (T - 14.4) + 46.4$$

Hệ thống áp dụng 4 ngưỡng cảnh báo `THI` tiêu chuẩn cho vận hành chuồng trại được cấu hình trong `src/config.py` và `models/model_metadata.json` như trình bày ở **Bảng 2.2**.

**Bảng 2.2:** Thang phân loại chỉ số Nhiệt – Ẩm (THI) và khuyến nghị vận hành chuồng trại

| Mức cảnh báo | Khoảng giá trị `THI` | Màu hiển thị | Tác động sinh lý & Khuyến nghị vận hành chuồng nuôi |
| :--- | :---: | :---: | :--- |
| **Bình thường** | $\text{THI} < 72,0$ | Xanh lá (`#2a9d8f`) | Môi trường chuồng nuôi thuận lợi; duy trì định mức cám, nước và thông gió tiêu chuẩn. |
| **Stress nhẹ** | $72,0 \le \text{THI} < 78,0$ | Vàng (`#e9c46a`) | Nhiệt ẩm bắt đầu tăng; tăng tốc quạt thông gió, kiểm tra nguồn nước mát, ưu tiên cho ăn sáng sớm / chiều mát. |
| **Stress trung bình** | $78,0 \le \text{THI} < 84,0$ | Cam (`#f4a261`) | Đàn gà chịu stress nhiệt rõ rệt, nguy cơ giảm ăn 5–15%; bật tối đa giàn làm mát (*cooling pad*), bổ sung điện giải và Vitamin C. |
| **Nguy hiểm** | $\text{THI} \ge 84,0$ | Đỏ (`#e63946`) | Nguy cơ sốc nhiệt và tăng tỷ lệ hao hụt cao; kích hoạt làm mát khẩn cấp, kiểm soát ẩm, tạm giãn bữa ăn giờ cao điểm nắng nóng. |

## 2.2. Bài toán Hồi quy chuỗi thời gian và Nguyên lý chống rò rỉ dữ liệu

Bài toán dự báo lượng thức ăn được phát biểu dưới dạng **Học có giám sát — Hồi quy trên dữ liệu bảng đa biến có yếu tố chuỗi thời gian (*Time-Series Tabular Regression*)**: với mỗi lứa nuôi $i$ tại ngày tuổi $t$, mô hình học hàm ánh xạ $f$ để dự báo biến mục tiêu liên tục không âm:

$$\hat{y}_{i,t} = f\left(\mathbf{x}_{i,t},\, \mathcal{H}_{i,<t}\right) \in \mathbb{R}_{\ge 0}$$

Trong đó $y_{i,t}$ (`feed_consumption_kg`) là tổng lượng thức ăn tiêu thụ ngày $t$ (kg), $\mathbf{x}_{i,t} \in \mathbb{R}^d$ là vector đặc trưng sinh học và vi khí hậu tại ngày $t$, còn $\mathcal{H}_{i,<t}$ là thông tin lịch sử từ các ngày trước đó ($t-1, t-2, t-3$) được tóm tắt qua các biến trễ (*lag features*) và trung bình trượt (*rolling features*).

Để mô hình phản ánh đúng năng lực triển khai thực tế và tránh **rò rỉ dữ liệu (*Data Leakage*)**, đề tài tuân thủ nghiêm ngặt bốn nguyên tắc:
1. **Chia tập theo trình tự thời gian của trọn vẹn lứa nuôi (*Chronological Batch Split*):** Tuyệt đối không chia ngẫu nhiên (*random split*), vì một lứa gà 45 ngày có tương quan nối tiếp rất chặt giữa ngày $t-1$, $t$ và $t+1$. Toàn bộ 25 lứa được sắp xếp theo ngày bắt đầu nuôi và chia thành 3 tập hoàn toàn tách biệt về `batch_id`: Train (15 lứa đầu), Validation (5 lứa kế), và Test khóa kín (5 lứa cuối).
2. **Kiểm định chéo theo nhóm lứa (*GroupKFold*):** Trong bước tối ưu siêu tham số trên tập Train, sử dụng `GroupKFold(n_splits=5)` nhóm theo `batch_id` (mỗi fold kiểm định gồm đúng 3 lứa trọn vẹn chưa từng xuất hiện ở 4 fold huấn luyện).
3. **Tính nhân quả nghiêm ngặt của biến trễ:** Biến trễ (`feed_lag_1`, `feed_rolling_mean_3d`) và tăng trọng (`weight_gain_1d`) chỉ được tính bằng phép `shift(1)` / `diff()` cô lập trong từng `batch_id`, tuyệt đối **không dùng `bfill()`** (điền ngược từ tương lai) cho ngày tuổi thứ 1.
4. **Đóng gói tiền xử lý bên trong `Pipeline`:** Toàn bộ bộ chuẩn hóa (`StandardScaler`) và mã hóa (`OneHotEncoder`) nằm trong `sklearn.pipeline.Pipeline`, đảm bảo các tham số thống kê ($\mu, \sigma$) chỉ được học (`fit`) trên tập huấn luyện của từng fold hoặc toàn bộ tập Train.

## 2.3. Cơ sở lý thuyết các thuật toán Machine Learning sử dụng

### 2.3.1. Linear Regression và Ridge Regression (Mô hình Baseline)

Mô hình hồi quy tuyến tính giả định đầu ra là tổ hợp tuyến tính của các đặc trưng: $\hat{y}_i = \mathbf{w}^T \mathbf{x}_i + b$. Tuy nhiên, trong dữ liệu chăn nuôi, các biến như `age_days`, `avg_weight_g`, `total_biomass_kg` và `feed_lag_1` tồn tại hiện tượng **đa cộng tuyến rất mạnh** ($r > 0,95$). **Ridge Regression** bổ sung thành phần điều chuẩn $L_2$ nhằm thu nhỏ phương sai trọng số và đảm bảo nghiệm ổn định:

$$\mathcal{L}_{\text{Ridge}}(\mathbf{w}) = \sum_{i=1}^{n} (y_i - \mathbf{w}^T \mathbf{x}_i)^2 + \lambda \|\mathbf{w}\|_2^2, \qquad \mathbf{w}^* = (\mathbf{X}^T \mathbf{X} + \lambda \mathbf{I})^{-1} \mathbf{X}^T \mathbf{y}$$

Ridge có tốc độ huấn luyện rất nhanh, dễ diễn giải và phù hợp làm **mốc chuẩn (Baseline)**, nhưng không tự nắm bắt được các quan hệ phi tuyến và có thể ngoại suy ra giá trị âm ở biên thấp.

### 2.3.2. Random Forest Regressor (Học kết hợp Bagging)

**Random Forest** thuộc họ học kết hợp (*Ensemble Learning*) theo cơ chế **Bagging** (*Bootstrap Aggregating*) kết hợp chọn ngẫu nhiên tập con đặc trưng (`max_features`) tại mỗi nút chia nhánh. Mô hình xây dựng $B$ cây quyết định hồi quy độc lập $T_b(\mathbf{x})$ trên các mẫu bootstrap và lấy trung bình cộng làm kết quả dự báo:

$$\hat{y}(\mathbf{x}) = \frac{1}{B} \sum_{b=1}^{B} T_b(\mathbf{x})$$

Tại mỗi nút, tiêu chuẩn chia nhánh chọn đặc trưng $j$ và ngưỡng $s$ tối thiểu hóa tổng sai số bình phương (MSE) ở hai vùng con $R_1(j,s)$ và $R_2(j,s)$:

$$\min_{j, s} \left[ \sum_{\mathbf{x}_i \in R_1(j,s)} (y_i - \bar{y}_{R_1})^2 + \sum_{\mathbf{x}_i \in R_2(j,s)} (y_i - \bar{y}_{R_2})^2 \right]$$

Nhờ trung bình hóa nhiều cây ít tương quan, Random Forest giảm mạnh phương sai (chống quá khớp hiệu quả), xử lý tốt phi tuyến và luôn cho dự báo nằm trong miền giá trị dương của tập huấn luyện. Hạn chế cốt lõi của thuật toán là **không thể ngoại suy vượt ra ngoài biên trên/biên dưới của tập huấn luyện**.

### 2.3.3. Gradient Boosting, XGBoost và LightGBM

Khác với Bagging xây dựng các cây song song, họ **Gradient Boosted Decision Trees (GBDT)** huấn luyện chuỗi $T$ cây tuần tự theo cơ chế cộng tính: $\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + \eta f_t(\mathbf{x}_i)$, trong đó cây mới $f_t$ học phần đạo hàm sai số còn lại của bước trước với tốc độ học $\eta$.

- **XGBoost (Extreme Gradient Boosting):** Tối thiểu hóa hàm mục tiêu có điều chuẩn rõ ràng $\mathcal{L}^{(t)} = \sum_{i=1}^{n} l(y_i, \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i)) + \gamma K + \frac{1}{2}\lambda \sum_{j=1}^K w_j^2$. Bằng khai triển Taylor bậc hai với $g_i = \partial_{\hat{y}^{(t-1)}} l$ và $h_i = \partial^2_{\hat{y}^{(t-1)}} l$, trọng số lá tối ưu và độ lợi chia nhánh được tính giải tích:

$$w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}, \qquad \text{Gain} = \frac{1}{2}\left[\frac{(\sum_{i \in I_L} g_i)^2}{\sum_{i \in I_L} h_i + \lambda} + \frac{(\sum_{i \in I_R} g_i)^2}{\sum_{i \in I_R} h_i + \lambda} - \frac{(\sum_{i \in I} g_i)^2}{\sum_{i \in I} h_i + \lambda}\right] - \gamma$$

- **LightGBM (Light Gradient Boosting Machine):** Sử dụng kỹ thuật rời rạc hóa theo biểu đồ tần suất (*Histogram-based*), chiến lược phát triển cây ưu tiên lá giảm mất mát lớn nhất (**Leaf-wise**), lấy mẫu theo gradient (**GOSS**) và gom đặc trưng loại trừ (**EFB**), cho tốc độ huấn luyện rất nhanh nhưng cần kiểm soát chặt `num_leaves` và `min_child_samples` để tránh quá khớp trên tập dữ liệu cỡ vừa.
- **Gradient Boosting (Scikit-learn):** Bản cài đặt GBDT chuẩn làm mô hình đối chứng bổ sung cùng nhóm Boosting.

Bên cạnh 5 thuật toán triển khai thực nghiệm, đề tài cũng phân tích lý thuyết hai mô hình chuỗi thời gian chuyên biệt là **Prophet** ($y(t) = g(t) + s(t) + h(t) + \varepsilon_t$) và **LSTM** (mạng hồi quy với 3 cổng kiểm soát $f_t, i_t, o_t$). Do dữ liệu trang trại gồm nhiều lứa ngắn ngày (45 ngày) phụ thuộc chủ yếu vào đặc trưng sinh học và vi khí hậu ngoại sinh thay vì một chuỗi đơn kéo dài nhiều năm, nhóm mô hình cây kết hợp đặc trưng trễ là lựa chọn phù hợp nhất (**Bảng 2.3**).

**Bảng 2.3:** So sánh lý thuyết các nhóm thuật toán hồi quy và chuỗi thời gian

| Thuật toán | Cơ chế học | Nắm bắt phi tuyến | Nhạy cảm Overfitting (dữ liệu cỡ vừa) | Ngoại suy ngoài miền Train | Khả năng giải thích | Vai trò trong đề tài |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Linear / Ridge** | Tuyến tính (+ điều chuẩn $L_2$) | Kém | Thấp | Tốt (nhưng dễ dự báo âm) | Rất cao ($w_j$) | Mốc chuẩn **Baseline** |
| **Random Forest** | Tree Ensemble (Bagging) | Rất tốt | Thấp – Trung bình | Hạn chế ở biên | Cao (**TreeSHAP**) | **Mô hình chính được chọn** |
| **XGBoost** | Tree Ensemble (Boosting bậc 2) | Rất tốt | Trung bình – Cao | Hạn chế ở biên | Cao (**TreeSHAP**) | Ứng viên chính đối sánh |
| **LightGBM** | Boosting (Leaf-wise + Histogram) | Rất tốt | Cao nếu ít dữ liệu | Hạn chế ở biên | Cao (**TreeSHAP**) | Ứng viên chính đối sánh |
| **Gradient Boosting** | Boosting chuẩn (Level-wise) | Rất tốt | Trung bình | Hạn chế ở biên | Cao (**TreeSHAP**) | Mô hình đối chứng G3.1 |
| **Prophet / LSTM** | Phân rã chuỗi / Deep Learning RNN | Trung bình – Rất tốt | Cao (với LSTM) | Tốt (xu hướng dài) | Cao / Thấp | Đối chiếu lý thuyết & mở rộng |

## 2.4. Tinh chỉnh siêu tham số bằng Optuna (TPE) và giải thích mô hình bằng SHAP

### 2.4.1. Tối ưu hóa Bayes với Optuna và bộ lấy mẫu TPE

Thay vì tìm kiếm lưới (*Grid Search*) tốn kém theo cấp số nhân hoặc tìm kiếm ngẫu nhiên (*Random Search*) không tận dụng lịch sử thử nghiệm, đề tài sử dụng **Optuna** với thuật toán **TPE (*Tree-structured Parzen Estimator*)**. Ở mỗi vòng thử nghiệm (*trial*), TPE chia các cấu hình siêu tham số $\theta$ đã đánh giá thành hai phân phối mật độ: $l(\theta)$ cho nhóm đạt kết quả tốt ($y < y^*$) và $g(\theta)$ cho nhóm còn lại, sau đó chọn cấu hình kế tiếp tối đa hóa tỷ số kỳ vọng cải thiện (*Expected Improvement*) tỷ lệ thuận với $l(\theta)/g(\theta)$. Kết hợp cùng `GroupKFold(n_splits=5)` cố định hạt giống `seed=42`, quá trình tìm kiếm vừa tái lập hoàn toàn vừa tránh quá khớp lên một phân chia đơn lẻ.

### 2.4.2. Giải thích mô hình bằng giá trị SHAP (TreeExplainer)

Dựa trên lý thuyết trò chơi hợp tác của Lloyd Shapley, **SHAP (*SHapley Additive exPlanations*)** phân rã dự báo của mô hình tại mẫu $\mathbf{x}$ thành tổng giá trị nền $\phi_0 = \mathbb{E}[f(\mathbf{X})]$ cộng với đóng góp biên $\phi_j$ của từng đặc trưng $j \in \{1,\dots,M\}$:

$$f(\mathbf{x}) = \phi_0 + \sum_{j=1}^{M} \phi_j, \qquad \phi_j = \sum_{S \subseteq N \setminus \{j\}} \frac{|S|!\,(M - |S| - 1)!}{M!}\left[f_{S \cup \{j\}}(\mathbf{x}_{S \cup \{j\}}) - f_S(\mathbf{x}_S)\right]$$

Với các mô hình cây quyết định như Random Forest, thuật toán **TreeSHAP (`shap.TreeExplainer`)** tính chính xác giá trị $\phi_j$ trong thời gian đa thức $O(T L D^2)$ (với $T$ số cây, $L$ số lá tối đa, $D$ độ sâu tối đa), cho phép giải thích rõ từng kg tăng/giảm của dự báo do quán tính tiêu thụ, sinh khối đàn hay stress nhiệt gây ra.

## 2.5. Các chỉ số đánh giá mô hình hồi quy

Để đánh giá toàn diện cả sai số tuyệt đối (kg cám) lẫn sai số tương đối (%) trên mọi quy mô đàn và giai đoạn tuổi gà, đề tài sử dụng đồng thời bốn chỉ số hồi quy chuẩn (**Bảng 2.4**), với $n$ là số mẫu, $y_i$ là giá trị thực tế, $\hat{y}_i$ là dự báo và $\bar{y}$ là trung bình thực tế.

**Bảng 2.4:** Tổng hợp công thức và vai trò của 4 chỉ số đánh giá hồi quy

| Chỉ số | Công thức toán học | Đơn vị | Ý nghĩa & Vai trò trong bài toán trang trại gà |
| :--- | :--- | :---: | :--- |
| **RMSE** | $\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$ | kg/ngày | Phạt nặng sai số ngoại lai lớn; là tiêu chí tối ưu chính trong CV để tránh dự báo hụt cám nghiêm trọng ở giai đoạn cao điểm. |
| **MAE** | $\frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$ | kg/ngày | Cho biết độ lệch trung bình mỗi ngày bằng kg cám — dễ diễn giải trực tiếp với người quản lý trang trại, ít bị kéo lệch bởi ngoại lai. |
| **MAPE** | $\frac{100\%}{n}\sum_{i=1}^{n}\left|\frac{y_i - \hat{y}_i}{\max(|y_i|, \epsilon)}\right|$ | % | Đo sai số tương đối bất biến theo quy mô; giúp so sánh công bằng giữa gà con tuần 1 (~150 kg) và gà lớn tuần 6 (~2.500 kg). |
| **$R^2$** | $1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}$ | Không | Tỷ lệ phương sai lượng thức ăn được mô hình giải thích so với trung bình; luôn dùng kèm RMSE/MAE/MAPE vì xu hướng tăng theo tuổi dễ làm $R^2$ cao. |

## 2.6. Công nghệ và thư viện triển khai

Hệ thống được phát triển trên **Python 3.12.10** trong môi trường ảo cô lập `.venv` với bộ thư viện mã nguồn mở chuẩn công nghiệp (được khóa danh sách trong `requirements.txt`):
- **Xử lý dữ liệu & tính toán khoa học:** `pandas` (3.1.2), `numpy` (2.5.5).
- **Học máy & tối ưu hóa:** `scikit-learn` (1.9.1 — `Pipeline`, `ColumnTransformer`, `GroupKFold`, `RandomForestRegressor`, `Ridge`, `GradientBoostingRegressor`, `permutation_importance`), `xgboost` (3.4.1), `lightgbm` (4.7.0), `optuna` (5.1.0), `joblib` (1.6.0).
- **Giải thích mô hình & trực quan hóa:** `shap` (0.54.1), `matplotlib` (3.11.2), `seaborn` (0.13.2).
- **Triển khai Web Demo, Notebook & Kiểm thử tự động:** `streamlit` (1.68.0), `jupyter` / `nbformat` / `nbconvert`, `pytest` (9.2.0).

---

# CHƯƠNG 3: PHÂN TÍCH DỮ LIỆU VÀ THIẾT KẾ HỆ THỐNG

## 3.1. Mô tả tập dữ liệu thô và Phân tích khám phá dữ liệu (EDA)

### 3.1.1. Cấu trúc tập dữ liệu thô

Tập dữ liệu thô `data/raw/poultry_feed_raw.csv` được khởi tạo bằng mô-đun mô phỏng sinh học `PoultryDataGenerator` (`src/data_generator.py`) bám sát bảng định mức sinh trưởng tiêu chuẩn của hai giống gà thịt công nghiệp **Ross 308** và **Cobb 500**, tích hợp biến động vi khí hậu theo mùa vụ, hiệu ứng giảm ăn khi gặp stress nhiệt, tự tương quan $AR(1)$ của khẩu phần ngày cùng các lỗi thực tế thường gặp ở trang trại (gián đoạn cảm biến/cân điện tử và sai sót nhập liệu).

Tập dữ liệu gồm **1.125 bản ghi** (`25` lứa nuôi `BATCH_001`–`BATCH_025` × `45` ngày tuổi/lứa) với **12 thuộc tính** kéo dài từ `05/01/2024` đến `08/02/2025` trên **5 chuồng nuôi** (`BARN_A`–`BARN_E`), gồm `585` bản ghi giống `Ross 308` (`13` lứa) và `540` bản ghi giống `Cobb 500` (`12` lứa). Chi tiết cấu trúc và tỷ lệ khuyết thiếu ban đầu được trình bày trong **Bảng 3.1**.

**Bảng 3.1:** Mô tả cấu trúc 12 thuộc tính của tập dữ liệu thô `poultry_feed_raw.csv`

| STT | Tên cột | Kiểu dữ liệu | Đơn vị / Miền giá trị | Số `NaN` (%) | Vai trò nghiệp vụ |
| :---: | :--- | :--- | :--- | :---: | :--- |
| 1 | `date` | `datetime64` | `2024-01-05` → `2025-02-08` | 0 (0,00%) | Mốc thời gian nhật ký chuồng nuôi |
| 2 | `batch_id` | `str` | `BATCH_001` – `BATCH_025` | 0 (0,00%) | Mã định danh lứa nuôi (khóa nhóm chuỗi thời gian) |
| 3 | `barn_id` | `str` | `BARN_A` – `BARN_E` | 0 (0,00%) | Mã chuồng nuôi (biến phân loại) |
| 4 | `breed` | `str` | `Ross 308`, `Cobb 500` | 0 (0,00%) | Giống gà thịt (biến phân loại) |
| 5 | `age_days` | `int64` | `1` – `45` ngày | 0 (0,00%) | Tuổi gà theo ngày |
| 6 | `flock_size` | `int64` | `7.706` – `14.928` con | 0 (0,00%) | Số cá thể còn sống trong chuồng tại ngày $t$ |
| 7 | `mortality_count` | `int64` | `0` – `30` con/ngày | 0 (0,00%) | Số gà chết / loại thải trong ngày |
| 8 | `avg_weight_g` | `float64` | `45,3` – `10.434,0` g *(có lỗi)* | **28 (2,49%)** | Trọng lượng cơ thể trung bình mẫu cân |
| 9 | `temperature_c` | `float64` | `15,0` – `60,8` °C *(có lỗi)* | **28 (2,49%)** | Nhiệt độ không khí trong chuồng nuôi |
| 10 | `humidity_pct` | `float64` | `46,4` – `127,2` % *(có lỗi)* | **28 (2,49%)** | Độ ẩm tương đối trong chuồng nuôi |
| 11 | `lighting_hours` | `float64` | `17,4` – `23,9` giờ/ngày | **28 (2,49%)** | Thời lượng chiếu sáng kích thích ăn |
| 12 | `feed_consumption_kg` | `float64` | `-63,56` – `9.674,01` kg *(có lỗi)* | 0 (0,00%) | **Biến mục tiêu:** Tổng lượng thức ăn tiêu thụ/ngày |

### 3.1.2. Kết quả Phân tích khám phá dữ liệu (EDA)

Quá trình khám phá dữ liệu trong `notebooks/01_EDA.ipynb` làm rõ sáu đặc trưng quan trọng làm cơ sở khoa học trực tiếp cho bước tiền xử lý và thiết kế mô hình:

**a) Phát hiện giá trị khuyết thiếu và ngoại lai trên dữ liệu thô:** Tập dữ liệu không có bản ghi trùng lặp (`0` dòng trùng), nhưng tồn tại đúng `28` giá trị thiếu (`2,49%`) ở mỗi cột cảm biến/cân nặng (`avg_weight_g`, `temperature_c`, `humidity_pct`, `lighting_hours`) — bao gồm cả `5` bản ghi nằm ngay tại biên ngày đầu (`age_days = 1`) hoặc ngày cuối (`age_days = 45`) của lứa nuôi. Biểu đồ Boxplot (**Hình 3.1**) phát hiện **11 bản ghi ngoại lai nghiêm trọng (`0,98%`)**: `3` bản ghi `feed_consumption_kg` bất hợp lý (giá trị âm `-63,56 kg`, `-39,86 kg` và đột biến nhập sai đơn vị `9.674,01 kg`), `3` lỗi cảm biến nhiệt độ nhảy tới `59,2–60,8°C`, `3` lỗi cảm biến độ ẩm vượt trần `121,0–127,2%`, và `2` lỗi cân nhảy vọt lên `9.844,6–10.434,0 g`.

![Hình 3.1: Biểu đồ Boxplot phát hiện các giá trị ngoại lai trên dữ liệu thô](../reports/figures/01_eda_outliers_boxplot.png)
*Hình 3.1: Biểu đồ Boxplot phát hiện các giá trị ngoại lai trên dữ liệu thô (`01_eda_outliers_boxplot.png`).*

**b) Phân phối biến mục tiêu và các đặc trưng chính:** Sau khi tạm lọc 11 điểm lỗi cảm biến cực đoan để quan sát phân phối sinh học thực (**Hình 3.2**), biến mục tiêu `feed_consumption_kg` trải rộng từ `114,52 kg` đến `2.967,36 kg/ngày` (trung bình `1.266,5 kg`, trung vị `1.310,3 kg`), có dạng phân bố rộng hơi đa đỉnh do tổng hợp nhiều quy mô đàn khác nhau (`7.706–14.928` con) xuyên suốt chu kỳ 45 ngày. Trọng lượng `avg_weight_g` lệch phải đặc trưng cho đường cong tăng trưởng tích lũy; nhiệt độ và độ ẩm có dạng đơn đỉnh gần chuẩn quanh `25,4°C` và `67,0%`.

![Hình 3.2: Phân phối (Histogram + KDE) của biến mục tiêu và các đặc trưng chính](../reports/figures/01_eda_distribution.png)
*Hình 3.2: Phân phối (Histogram + KDE) của biến mục tiêu và các đặc trưng chính (`01_eda_distribution.png`).*

**c) Đường cong tiêu thụ thức ăn theo tuổi gà và so sánh giống gà:** Biểu đồ đường theo `age_days` (**Hình 3.3**) khẳng định lượng thức ăn tiêu thụ tuân theo đường cong chữ S (Sigmoid), tăng mạnh từ `13,57–14,55 g/con/ngày` ở ngày 1 lên `188,61–191,23 g/con/ngày` ở ngày 45. Dải độ lệch chuẩn (`± SD`) ở biểu đồ tổng lượng ăn cả đàn rộng hơn nhiều so với biểu đồ bình quân mỗi con do tác động nhân tính của quy mô chuồng `flock_size`. Ở ngày tuổi 45, `Cobb 500` đạt trọng lượng trung bình nhỉnh hơn (`3.341,97 g` so với `3.209,69 g` của `Ross 308`) với định mức tiêu thụ tiết kiệm hơn nhẹ (`188,61` so với `191,23 g/con/ngày`).

![Hình 3.3: Xu hướng tiêu thụ thức ăn theo tuổi gà giữa giống Ross 308 và Cobb 500](../reports/figures/01_eda_feed_by_age.png)
*Hình 3.3: Xu hướng tiêu thụ thức ăn theo tuổi gà giữa giống Ross 308 và Cobb 500 (`01_eda_feed_by_age.png`).*

**d) Tương tác sinh khối và hiện tượng stress nhiệt:** Biểu đồ phân tán (**Hình 3.4**) chỉ rõ hai quan hệ phi tuyến then chốt: (1) mối quan hệ giữa `avg_weight_g` và `feed_consumption_kg` tách thành hình quạt rõ rệt theo màu `flock_size` — gợi ý trực tiếp việc tạo đặc trưng tích `total_biomass_kg`; (2) trên toàn chu kỳ, nhiệt độ chuồng cao tập trung ở giai đoạn úm gà con (khi lượng ăn còn nhỏ), nhưng khi tách riêng giai đoạn vỗ béo (`age_days >= 28`), đường hồi quy dốc xuống rõ rệt với **tương quan âm `r = -0,57`**, minh chứng rõ nét hiện tượng giảm ăn do stress nhiệt.

![Hình 3.4: Mối quan hệ giữa trọng lượng, nhiệt độ chuồng và hiện tượng stress nhiệt](../reports/figures/01_eda_scatter_relationships.png)
*Hình 3.4: Mối quan hệ giữa trọng lượng, nhiệt độ chuồng và hiện tượng stress nhiệt (`01_eda_scatter_relationships.png`).*

**e) Ma trận tương quan và biến động thời tiết theo mùa vụ:** Ma trận tương quan Pearson (**Hình 3.5**) cho thấy `age_days` (`r = 0,91`) và `avg_weight_g` (`r = 0,89`) tương quan thuận mạnh nhất với `feed_consumption_kg`, nhưng đồng thời hai biến này có **đa cộng tuyến cực cao (`r = 0,98`)** — giải thích lý do phải áp dụng điều chuẩn `Ridge` cho Baseline và các mô hình cây trong bước huấn luyện. Ngoài ra, **Hình 3.6** cho thấy chu kỳ thời tiết thay đổi rõ rệt qua 14 tháng `01/2024 – 02/2025` (mùa hè nóng ẩm đỉnh điểm tháng 6–9 với nhiệt độ TB ~28°C và độ ẩm ~75%, mùa đông mát khô tháng 12–02 với nhiệt độ TB ~18–24°C), cho thấy sự cần thiết của mã hóa chu kỳ tháng `month_sin`, `month_cos`.

![Hình 3.5: Ma trận tương quan Pearson giữa các biến số trên dữ liệu sạch EDA](../reports/figures/01_eda_correlation_heatmap.png)
*Hình 3.5: Ma trận tương quan Pearson giữa các biến số trên dữ liệu sạch EDA (`01_eda_correlation_heatmap.png`).*

![Hình 3.6: Biến động nhiệt độ và độ ẩm chuồng nuôi theo mùa vụ năm 2024–2025](../reports/figures/01_eda_seasonal_climate.png)
*Hình 3.6: Biến động nhiệt độ và độ ẩm chuồng nuôi theo mùa vụ năm 2024–2025 (`01_eda_seasonal_climate.png`).*

## 3.2. Quy trình tiền xử lý và làm sạch dữ liệu (G2.2)

Dựa trên các phát hiện từ EDA, lớp `FeedDataProcessor` (`src/data_processor.py`) chuẩn hóa quy trình làm sạch gồm ba bước nối tiếp và hoàn toàn tái lập:

1. **Phát hiện và chuyển ngoại lai thành `NaN` (`detect_and_mask_outliers`):** Thay vì xóa bỏ dòng (làm đứt gãy chuỗi 45 ngày liên tiếp của lứa nuôi), mọi giá trị bất thường được đánh dấu thành `NaN` thông qua hai tầng kiểm soát:
   - *Tầng 1 — Ngưỡng vật lý/sinh học toàn cục (`ProjectConfig.physical_bounds`):* `age_days` $\in [1, 100]$, `flock_size` $\in [1, 100.000]$, `mortality_count` $\in [0, 10.000]$, `avg_weight_g` $\in [25, 4.800]$ g, `temperature_c` $\in [10, 45]$ °C, `humidity_pct` $\in [20, 100]$ %, `lighting_hours` $\in [0, 24]$ giờ, và `feed_consumption_kg` $\in (0, 5.000]$ kg.
   - *Tầng 2 — Kiểm tra ngoại lai cục bộ theo tuần tuổi (`age_week`):* Tính biên $Q_1 - 3\cdot\text{IQR}$ và $Q_3 + 3\cdot\text{IQR}$ trong từng tuần tuổi cho `avg_weight_g`, `temperature_c`, `humidity_pct` và lượng ăn chuẩn hóa theo đàn `feed_per_bird_g` nhằm bắt các lỗi sai lệch theo độ tuổi mà không làm sai lệch biến thiên tự nhiên giữa các chuồng.
2. **Nội suy khuyết thiếu cô lập theo từng lứa (`impute_missing_by_batch`):** Sắp xếp dữ liệu theo `(batch_id, age_days, date)` và thực hiện nội suy tuyến tính `interpolate(method="linear")` kết hợp `.bfill().ffill()` **độc lập trong từng `batch_id`**. Thiết kế này bảo đảm các giá trị biên (ngày 1 và ngày 45) chỉ sử dụng thông tin cùng lứa, tuyệt đối không rò rỉ dữ liệu giữa hai lứa liền kề.
3. **Bộ biến đổi đặc trưng chống rò rỉ (`build_preprocessing_pipeline`):** Đóng gói `ColumnTransformer` gồm hai nhánh: nhánh biến số (`SimpleImputer(strategy="median")` → `StandardScaler`/`RobustScaler`) và nhánh biến phân loại `barn_id`, `breed` (`SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`), chỉ `fit` duy nhất trên tập Train.

Kết quả làm sạch lưu tại `data/processed/poultry_feed_clean.csv` và `reports/g2_2_cleaning_summary.json` được đối chiếu đầy đủ ở **Bảng 3.2** và **Hình 3.7**. Toàn bộ `1.125` bản ghi được bảo toàn (`rows_before = rows_after = 1.125`), toàn bộ `11` ngoại lai và `112` giá trị thiếu ban đầu (`123` ô dữ liệu) được nội suy mượt mà, đưa số missing về **0** trên toàn tập dữ liệu.

**Bảng 3.2:** Thống kê đối chiếu Trước và Sau làm sạch dữ liệu (`reports/g2_2_cleaning_summary.json`)

| Biến số | Missing ban đầu | Outlier phát hiện | Tổng giá trị nội suy | Missing sau xử lý | Min (Trước → Sau) | Max (Trước → Sau) | Mean (Trước → Sau) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `age_days` | 0 | 0 | 0 | 0 | 1,0 → 1,0 | 45,0 → 45,0 | 23,00 → 23,00 |
| `flock_size` | 0 | 0 | 0 | 0 | 7.706 → 7.706 | 14.928 → 14.928 | 11.282,99 → 11.282,99 |
| `mortality_count` | 0 | 0 | 0 | 0 | 0,0 → 0,0 | 30,0 → 30,0 | 9,59 → 9,59 |
| `avg_weight_g` | 28 | **2** | **30** | **0** | 45,3 → 45,3 | **10.434,0 → 3.556,2** | 1.369,84 → 1.352,53 |
| `temperature_c` | 28 | **3** | **31** | **0** | 15,0 → 15,0 | **60,8 → 35,2** | 25,47 → 25,38 |
| `humidity_pct` | 28 | **3** | **31** | **0** | 46,4 → 46,4 | **127,2 → 91,2** | 67,20 → 67,00 |
| `lighting_hours` | 28 | 0 | **28** | **0** | 17,4 → 17,4 | 23,9 → 23,9 | 19,65 → 19,64 |
| `feed_consumption_kg` | 0 | **3** | **3** | **0** | **-63,56 → 114,52** | **9.674,01 → 2.967,36** | 1.272,51 → 1.269,55 |

![Hình 3.7: Biểu đồ Boxplot đối chiếu phân bố và ngoại lai Trước vs Sau làm sạch dữ liệu](../reports/figures/02_cleaning_before_after.png)
*Hình 3.7: Biểu đồ Boxplot đối chiếu phân bố và ngoại lai Trước vs Sau làm sạch dữ liệu (`02_cleaning_before_after.png`).*

## 3.3. Trích xuất đặc trưng (Feature Engineering) và Phân chia tập dữ liệu (G2.3)

### 3.3.1. Trích xuất 10 đặc trưng nghiệp vụ và chuỗi thời gian

Từ tập dữ liệu sạch 12 cột, phương thức `FeedDataProcessor.engineer_features()` xây dựng thêm **10 đặc trưng mới** (nâng tổng số đặc trưng mô hình lên `19` cột đầu vào gốc gồm `17` biến số + `2` biến phân loại `barn_id`, `breed`; sau `OneHotEncoder` tạo thành ma trận **24 đặc trưng**) và xuất ra `data/processed/poultry_feed_features.csv` (`1.125 × 23` cột, `0` giá trị thiếu). Chi tiết từng đặc trưng và tương quan với biến mục tiêu được tổng hợp tại **Bảng 3.3**.

**Bảng 3.3:** Danh sách 10 đặc trưng mới trích xuất trong bước Feature Engineering (`src/data_processor.py`)

| Nhóm đặc trưng | Tên đặc trưng mới | Công thức tính toán | Tương quan Pearson với `feed_consumption_kg` | Ý nghĩa sinh học / kỹ thuật |
| :--- | :--- | :--- | :---: | :--- |
| **Vi khí hậu & Stress nhiệt** | `thi` | $0.8T + \frac{RH}{100}(T - 14.4) + 46.4$ | -0,6307 | Chỉ số stress nhiệt tổng hợp kết hợp nhiệt độ và độ ẩm. |
| | `optimal_temp_c` | Tuyến tính từ $32,0^\circ\text{C}$ (ngày 1) xuống $21,0^\circ\text{C}$ (từ ngày 28) | -0,9075 | Nhiệt độ thoải mái mục tiêu thay đổi theo tuần tuổi úm → vỗ béo. |
| | `temp_deviation_c` | `temperature_c - optimal_temp_c` | +0,2595 | Phân biệt nhiệt độ úm ấm áp ở tuần 1 với nóng bất thường ở tuần 5–6. |
| **Sinh học & Mùa vụ** | `total_biomass_kg` | `flock_size * avg_weight_g / 1000.0` | **+0,9523** | Tổng sinh khối cả đàn — giải quyết tương tác nhân tính đàn × trọng lượng. |
| | `mortality_rate_pct` | $\frac{\text{mortality\_count}}{\max(\text{flock\_size} + \text{mortality\_count}, 1)} \times 100$ | +0,0845 | Tỷ lệ hao hụt chuẩn hóa theo quy mô đầu ngày, phản ánh sức khỏe đàn. |
| | `month_sin`, `month_cos` | $\sin(\frac{2\pi m}{12}),\, \cos(\frac{2\pi m}{12})$ | +0,1152 / -0,0797 | Mã hóa tính tuần hoàn 12 tháng tránh đứt gãy giữa tháng 12 và tháng 1. |
| **Chuỗi thời gian (cô lập `batch_id`)** | `feed_lag_1` | `shift(1)` của `feed_consumption_kg` trong cùng lứa | **+0,9948** | Quán tính tiêu thụ thức ăn ngày liền trước. |
| | `feed_rolling_mean_3d` | Trung bình trượt `shift(1).rolling(3, min_periods=1)` | **+0,9948** | Làm mượt nhiễu khẩu phần 3 ngày gần nhất, tăng độ ổn định dự báo. |
| | `weight_gain_1d` | `diff()` của `avg_weight_g` trong cùng lứa | **+0,8736** | Tốc độ tăng trọng ngày phản ánh nhu cầu năng lượng tích lũy mô cơ. |

**Quy ước chống rò rỉ dữ liệu ngày đầu tiên (`age_days == 1`):** Do ngày đầu tiên nhập chuồng chưa có lịch sử ngày hôm trước, tuyệt đối **không dùng `bfill()`** trên biến mục tiêu `feed_consumption_kg` (vì sẽ để lọt nhãn ngày 1 hoặc ngày 2 vào đặc trưng đầu vào). Hệ thống gán giá trị khởi tạo tường minh bằng **`0.0`** cho `feed_lag_1`, `feed_rolling_mean_3d` và `weight_gain_1d` tại `age_days == 1`. Tính chất không rò rỉ này được xác minh bằng unit test tự động `test_feature_engineering_has_no_future_leakage` (thay đổi giá trị mục tiêu ngày $t$ và $t+1$ không làm thay đổi đặc trưng trễ tại ngày $t$).

### 3.3.2. Chiến lược chia tập cố định theo lứa nuôi (`Chronological Batch Split`)

Toàn bộ `25` lứa nuôi được sắp xếp theo ngày bắt đầu nuôi tăng dần và chia cố định theo tỷ lệ **60% / 20% / 20%** thành 3 tập hoàn toàn không trùng lặp `batch_id`, lưu chuẩn tại `reports/data_split_info.json` để sử dụng thống nhất xuyên suốt G2.3, G3.1, G3.2, G4.1 và G4.2 (**Bảng 3.4**).

**Bảng 3.4:** Phân chia cố định Train / Validation / Test theo trình tự thời gian lứa nuôi (`reports/data_split_info.json`)

| Tập dữ liệu | Số lứa | Số dòng (%) | Danh sách `batch_id` | Khoảng thời gian | Mục đích sử dụng |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **Train** | 15 | 675 (60%) | `BATCH_001` – `BATCH_015` | `2024-01-05` → `2024-09-11` | `fit` `ColumnTransformer`, huấn luyện mô hình & 5-Fold `GroupKFold` Optuna |
| **Validation** | 5 | 225 (20%) | `BATCH_016` – `BATCH_020` | `2024-08-17` → `2024-11-25` | So sánh Baseline (G2.3), đa mô hình (G3.1) & chốt mô hình tối ưu (G3.2) |
| **Test (Khóa kín)** | 5 | 225 (20%) | `BATCH_021` – `BATCH_025` | `2024-10-31` → `2025-02-08` | **Khóa kín tuyệt đối** đến G4.1; chỉ đánh giá một lần duy nhất, không tái huấn luyện |

## 3.4. Thiết kế kiến trúc hệ thống phần mềm và giao diện Web Demo

### 3.4.1. Kiến trúc phần mềm hướng đối tượng (OOP) và đảm bảo Train-Serving Consistency

Hệ thống được tổ chức theo kiến trúc phân lớp rõ ràng trong thư mục `src/`, tách biệt trách nhiệm giữa cấu hình, xử lý dữ liệu, huấn luyện, đánh giá và suy luận (**Bảng 3.5**):

```mermaid
flowchart LR
    A["PoultryDataGenerator\n(data_generator.py)"] --> B["FeedDataProcessor\n(data_processor.py)"]
    B -->|"Clean + 19 Features\n+ Chronological Split"| C["ModelTrainer\n(model_trainer.py)"]
    C -->|"Pipeline + Optuna\n5-Fold GroupKFold"| D["best_feed_model.joblib\n+ model_metadata.json"]
    D --> E["RegressionEvaluator\n(evaluator.py)\nG4.1 Test + G4.2 SHAP"]
    B -->|"Tái sử dụng\nengineer_features()"| F["FeedPredictor\n(predictor.py)"]
    D --> F
    F --> G["Web Demo Streamlit\n(app/streamlit_app.py)\n3 Tab tương tác"]
```

**Bảng 3.5:** Kiến trúc các module phần mềm hướng đối tượng trong dự án

| Module | Lớp chính | Trách nhiệm cốt lõi |
| :--- | :--- | :--- |
| `src/config.py` | `ProjectConfig` | Quản lý tập trung toàn bộ đường dẫn dữ liệu/mô hình/báo cáo, danh sách đặc trưng, ngưỡng vật lý (`physical_bounds`) và ngưỡng cảnh báo `thi_thresholds`. |
| `src/data_generator.py` | `PoultryDataGenerator`, `BreedProfile` | Mô phỏng dữ liệu sinh trưởng Gompertz chuẩn Ross 308 & Cobb 500 kèm stress nhiệt, mùa vụ và nhiễu/ngoại lai thực tế. |
| `src/data_processor.py` | `FeedDataProcessor` | Làm sạch ngoại lai 2 tầng, nội suy theo từng `batch_id`, trích xuất 10 đặc trưng mới, chia tập cố định và khởi tạo `ColumnTransformer`. |
| `src/model_trainer.py` | `ModelTrainer`, `NaivePersistenceRegressor` | Đóng gói `Pipeline(preprocessor + regressor)`, chạy benchmark Baseline (G2.3), 5 mô hình mặc định (G3.1) và tối ưu Optuna + `GroupKFold(5)` (G3.2). |
| `src/evaluator.py` | `RegressionEvaluator`, `EvaluationMetrics` | Tính toán 4 chỉ số hồi quy, chạy đánh giá đa chiều tập Test khóa kín (G4.1), tính SHAP `TreeExplainer` + Permutation Importance và phân nhóm lỗi (G4.2). |
| `src/predictor.py` | `FeedPredictor` | Dịch vụ suy luận thời gian thực (`predict_single`, `predict_batch`), kiểm tra ràng buộc đầu vào chặt chẽ, phân loại cảnh báo THI và đối chiếu đường cong chuẩn 45 ngày. |
| `run_pipeline.py` | CLI Runner | Tái lập toàn bộ pipeline G2.1 → G4.2 bằng một câu lệnh duy nhất (hỗ trợ `--skip-tuning`, `--skip-data-gen`, `--trials`, `--run-tests`). |

**Đảm bảo nhất quán Train-Serving (*Train-Serving Consistency*):** Một rủi ro phổ biến khi đưa mô hình Học máy vào thực tế là sai lệch công thức tính đặc trưng giữa lúc huấn luyện và lúc dự báo. Dự án giải quyết triệt để vấn đề này theo hai cơ chế: (1) tệp `models/best_feed_model.joblib` lưu trọn bộ `sklearn.pipeline.Pipeline` gồm cả `ColumnTransformer` đã `fit` trên tập Train lẫn mô hình `RandomForestRegressor`; (2) `FeedPredictor` không viết lại công thức đặc trưng mà gọi trực tiếp `FeedDataProcessor.engineer_features(..., preserve_existing_lags=True)` để sinh chính xác 19 đặc trưng đầu vào theo đúng thứ tự trong `models/model_metadata.json`. Ở chế độ `predict_batch`, nếu tệp CSV người dùng tải lên chưa có cột `feed_lag_1`, `FeedPredictor` còn hỗ trợ tự động **dự báo đệ quy từng ngày** theo từng `batch_id`.

### 3.4.2. Thiết kế giao diện ứng dụng Web Demo (`app/streamlit_app.py`)

Giao diện Web Demo được xây dựng bằng **Streamlit** (`layout="wide"`, tiếng Việt trực quan, tối ưu hiệu năng bằng `@st.cache_resource` và `@st.cache_data`) gồm thanh bên **Sidebar** (hiển thị thông tin sinh viên, thuật toán đang chạy, 4 chỉ số chính thức tập Test độc lập, thang ngưỡng THI và hướng dẫn nhanh) và **3 Tab chức năng**:
- **Tab 1 — Dự báo đơn lẻ (Theo ngày & chuồng nuôi):** Cung cấp 3 nút kịch bản mẫu 1-click (*Gà con 7 ngày*, *Gà trưởng thành 35 ngày*, *Trời nắng nóng 37°C*), form nhập liệu đầy đủ bên trái; cột phải hiển thị 3 thẻ KPI (`Lượng thức ăn dự báo`, `Định mức g/con`, `Chỉ số THI & độ lệch nhiệt`), hộp cảnh báo màu sắc theo 4 cấp độ THI kèm khuyến nghị kỹ thuật, biểu đồ đường cong chuẩn 45 ngày đánh dấu điểm dự báo hiện tại và bảng kiểm tra 19 đặc trưng đầu vào.
- **Tab 2 — Dự báo hàng loạt (Upload CSV theo lứa):** Cung cấp nút tải tệp mẫu 45 ngày (`data/sample_demo_upload.csv`), tùy chọn chạy thử tức thì hoặc upload tệp `.csv` tùy biến; hiển thị 4 KPI tổng hợp (tổng lượng cám cả lứa, trung bình/ngày, định mức g/con, số ngày cảnh báo THI), biểu đồ 2 tầng (Thức ăn dự báo vs chuẩn và Nhiệt độ/THI theo ngày tuổi), bảng chi tiết và nút xuất tệp kết quả `.csv`.
- **Tab 3 — Hiệu năng mô hình & Phân tích dữ liệu:** Đọc trực tiếp toàn bộ báo cáo từ `reports/` và `models/model_metadata.json` (không hard-code số liệu) để trình bày 4 KPI tập Test độc lập, bảng siêu tham số tối ưu, bảng đối chiếu Validation vs Test, xếp hạng SHAP, bảng chuyển đổi Top 10 lỗi theo `kg`/`%`, bảng G3.1/G3.2 và thư viện xem phóng lớn trọn bộ **16 biểu đồ 300 dpi**.

---

# CHƯƠNG 4: THỰC NGHIỆM, ĐÁNH GIÁ VÀ KIỂM THỬ HỆ THỐNG

## 4.1. Thiết lập môi trường thực nghiệm và thiết kế kịch bản thử nghiệm

Toàn bộ thực nghiệm được thực thi trong môi trường ảo cô lập `.venv` trên hệ điều hành Windows (`Python 3.12.10`, `scikit-learn 1.9.1`, `xgboost 3.4.1`, `lightgbm 4.7.0`, `optuna 5.1.0`, `shap 0.54.1`, `streamlit 1.68.0`, `pytest 9.2.0`) với hạt giống ngẫu nhiên cố định **`random_state = 42`** để đảm bảo khả năng tái lập 100%.

Thiết kế thực nghiệm tuân thủ quy trình đánh giá phân tầng nghiêm ngặt gồm 5 bước: (1) kiểm định giá trị của Feature Engineering thông qua so sánh mốc Baseline Trước và Sau FE trên tập Validation (G2.3); (2) đối sánh 5 thuật toán ở cấu hình mặc định chuẩn để nhận diện độ phi tuyến và dấu hiệu Overfitting (G3.1); (3) tối ưu hóa siêu tham số bằng **Optuna (`TPESampler(seed=42)`)** trên **5-Fold `GroupKFold`** chỉ trên tập Train (`675` dòng) và chọn mô hình tốt nhất dựa trên tập Validation (`225` dòng) (G3.2); (4) mở khóa và đánh giá một lần duy nhất trên **tập Test độc lập** (`225` dòng mùa đông `BATCH_021`–`BATCH_025`) mà không huấn luyện lại (G4.1); và (5) giải thích mô hình bằng SHAP, phân tích Top lỗi dự báo và chạy kiểm thử tự động 33 bài test gồm 10 kịch bản biên (G4.2).

## 4.2. Kết quả mô hình Baseline và hiệu quả của Feature Engineering (G2.3)

Để đo lường định lượng đóng góp thực sự của 10 đặc trưng mới, thực nghiệm G2.3 so sánh 5 cấu hình Baseline trên cùng tập Train (`675` dòng) và Validation (`225` dòng) với bộ `ColumnTransformer` chỉ `fit` trên tập Train (**Bảng 4.1**, trích từ `reports/g2_3_baseline_comparison.csv`).

**Bảng 4.1:** Hiệu năng các mô hình Baseline Trước và Sau Feature Engineering (`reports/g2_3_baseline_comparison.csv`)

| Mô hình Baseline | Số đặc trưng đầu vào | Train RMSE (kg) | Train MAE (kg) | Train $R^2$ | Val RMSE (kg) | Val MAE (kg) | Val MAPE (%) | Val $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ridge Regression (After FE)** | 19 | 52,26 | 39,28 | 0,9946 | **46,38** | **36,59** | **5,55%** | **0,9952** |
| **Linear Regression (After FE)** | 19 | 51,20 | 39,20 | 0,9948 | 52,68 | 42,35 | 6,56% | 0,9938 |
| **Naive Persistence (`feed_lag_1`)** | 19 | 95,57 | 75,53 | 0,9819 | 72,00 | 59,27 | 8,54% | 0,9884 |
| **Linear Regression (Before FE)** | 9 | 153,69 | 122,37 | 0,9532 | 157,18 | 121,41 | 23,25% | 0,9448 |
| **Ridge Regression (Before FE)** | 9 | 153,75 | 122,48 | 0,9532 | 157,21 | 121,62 | 23,08% | 0,9447 |

![Hình 4.1: Hiệu năng các mô hình Baseline và tác động của Feature Engineering](../reports/figures/03_baseline_performance.png)
*Hình 4.1: Hiệu năng các mô hình Baseline và tác động của Feature Engineering (`03_baseline_performance.png`).*

**Phân tích kết quả G2.3:**
- **Bước nhảy vọt từ Feature Engineering:** Trước khi tạo đặc trưng mới, cả `Linear Regression` và `Ridge Regression` chỉ đạt `Val RMSE ≈ 157,2 kg` (`Val MAPE > 23%`) — thậm chí kém xa mô hình ngây thơ `Naive Persistence` (`Val RMSE = 72,00 kg`). Nguyên nhân là mô hình tuyến tính không thể tự biểu diễn tương tác nhân tính giữa `flock_size` và `avg_weight_g` cũng như quán tính tiêu thụ theo chuỗi ngày (thể hiện rõ ở điểm phân tán dự báo âm xuống gần `-300 kg` tại **Hình 4.1**). Sau khi bổ sung 10 đặc trưng mới, **`Ridge Regression (After FE)`** giảm mạnh **`Val RMSE` từ `157,21 kg` xuống `46,38 kg`** (**giảm 70,5%**), `Val MAE` giảm từ `121,62 kg` xuống `36,59 kg`, `Val MAPE` giảm từ `23,08%` xuống `5,55%`, và vượt xa mốc `Naive Persistence` tới **35,6%**.
- **Vai trò của điều chuẩn $L_2$:** Do các đặc trưng mới (`feed_lag_1`, `feed_rolling_mean_3d`, `total_biomass_kg`, `avg_weight_g`) có đa cộng tuyến cao, `Linear Regression (After FE)` có `Val RMSE = 52,68 kg` trong khi `Ridge (alpha=1.0)` ổn định trọng số tốt hơn, hạ `Val RMSE` xuống còn `46,38 kg`.

## 4.3. So sánh đa mô hình ở tham số mặc định chuẩn (G3.1)

Tiếp nối mốc `Ridge Regression` tốt nhất từ G2.3, thực nghiệm G3.1 huấn luyện và đối sánh 5 thuật toán trên cùng 19 đặc trưng đầu vào với tham số mặc định chuẩn (chưa tinh chỉnh siêu tham số). Kết quả chi tiết từ `reports/g3_1_model_comparison.csv` được tổng hợp trong **Bảng 4.2** và trực quan hóa ở **Hình 4.2**.

**Bảng 4.2:** So sánh hiệu năng 5 mô hình ở tham số mặc định chuẩn trên Train và Validation (`reports/g3_1_model_comparison.csv`)

| Mô hình (Mặc định chuẩn) | Train RMSE (kg) | Val RMSE (kg) | Overfit Gap (Val - Train) | Val MAE (kg) | Val MAPE (%) | Val $R^2$ | Min Val Pred (kg) | Thời gian Train (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ridge Regression** (`alpha=1.0`) | 52,26 | **46,38** | -5,87 | **36,59** | 5,55% | **0,9952** | **-9,65** *(1 âm)* | 0,0446 |
| **XGBoost** (`n=200, lr=0.05`) | 6,78 | 57,48 | **+50,70** | 42,05 | 3,64% | 0,9926 | 129,38 | 1,4253 |
| **Random Forest** (`n=200`) | 23,44 | 57,60 | **+34,17** | 41,74 | **3,57%** | 0,9926 | 130,47 | 0,1970 |
| **LightGBM** (`n=200, lr=0.05`) | 18,56 | 61,23 | **+42,66** | 43,18 | 3,75% | 0,9916 | 152,32 | 0,0951 |
| **Gradient Boosting** (mặc định) | 28,85 | 63,45 | **+34,60** | 46,03 | 4,12% | 0,9910 | 149,90 | 0,1817 |

![Hình 4.2: So sánh hiệu năng 5 mô hình ở tham số mặc định chuẩn G3.1](../reports/figures/04_g3_1_model_comparison.png)
*Hình 4.2: So sánh hiệu năng 5 mô hình ở tham số mặc định chuẩn G3.1 (`04_g3_1_model_comparison.png`).*

**Phân tích chuyên sâu hiện tượng Overfitting và hạn chế của từng họ mô hình:**
1. **Lợi thế phi tuyến của nhóm cây quyết định ở giai đoạn gà nhỏ:** Khi phân tích theo từng giai đoạn tuổi gà (trong `04_model_training_comparison.ipynb`), 4 mô hình cây/Boosting vượt trội hoàn toàn ở **Tuần 1 (`1–7` ngày)** với `RMSE` chỉ `12,46–17,43 kg` (so với `Ridge = 47,28 kg`), đưa `Val MAPE` xuống chỉ còn **`3,57%–4,12%`** và đảm bảo **100% dự báo luôn dương** (`min >= 129,38 kg`). Ngược lại, `Ridge Regression` bị sai số lớn ở gà con và **dự báo giá trị âm phi lý (`-9,65 kg`)** tại ngày tuổi thứ 1, đẩy `Val MAPE` lên cao nhất (`5,55%`).
2. **Dấu hiệu Overfitting rõ rệt ở tham số mặc định:** Với tập Train cỡ vừa (`675` dòng), cấu hình mặc định sâu và thiếu điều chuẩn làm các mô hình Boosting/Forest học vẹt nhiễu tập Train: `XGBoost` có `Train RMSE = 6,78 kg` nhưng `Val RMSE = 57,48 kg` (chênh lệch quá khớp `+50,70 kg`); `LightGBM` có khoảng cách `+42,66 kg` (`num_leaves=31` quá lớn); `Random Forest` (`max_depth=None`) có khoảng cách `+34,17 kg`. Đây là cơ sở trực tiếp để tiến hành tinh chỉnh siêu tham số kiểm soát độ phức tạp ở G3.2.

## 4.4. Tinh chỉnh siêu tham số bằng Optuna và Chống Overfitting bằng 5-Fold GroupKFold (G3.2)

Thực nghiệm G3.2 chạy **Optuna (`TPESampler(seed=42)`)** tối ưu `CV RMSE` trên **`GroupKFold(n_splits=5)` nhóm theo `batch_id`** hoàn toàn trên 15 lứa Train (`XGBoost` 50 trials, `LightGBM` 50 trials, `Random Forest` 45 trials, `Ridge` 40 trials — tổng 185 trials × 5 folds = 925 lần huấn luyện). Sau đó mỗi mô hình tối ưu được huấn luyện lại trên trọn bộ 15 lứa Train và đánh giá độc lập trên 5 lứa Validation. Kết quả đối chiếu Trước (G3.1) và Sau tối ưu (G3.2) từ `reports/g3_2_tuning_comparison.csv` được trình bày trong **Bảng 4.3** và **Hình 4.3**.

**Bảng 4.3:** Đối chiếu Trước (G3.1) và Sau tinh chỉnh Optuna với 5-Fold GroupKFold (`reports/g3_2_tuning_comparison.csv`)

| Mô hình | Giai đoạn | 5-Fold CV RMSE (kg) | Train RMSE (kg) | Val RMSE (kg) | Val MAE (kg) | Val MAPE (%) | Val $R^2$ | Overfit Gap (kg) | Min Val Pred (kg) | Trials (Thời gian) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | Trước (G3.1) | 72,48 | 23,44 | 57,60 | 41,74 | 3,57% | 0,9926 | 34,17 | 130,47 | 0 (—) |
| **Random Forest** ★ | **Sau (G3.2)** | **69,71** (-2,78) | **29,39** | **53,09** (-4,52) | **38,47** | **3,46%** | **0,9937** | **23,69** (-30,7%) | **137,63** | 45 (45,94s) |
| **XGBoost** | Trước (G3.1) | 72,66 | 6,78 | 57,48 | 42,05 | 3,64% | 0,9926 | 50,70 | 129,38 | 0 (—) |
| **XGBoost** | Sau (G3.2) | **60,09** (-12,57) | 24,73 | 64,74 (+7,26) | 47,46 | 4,20% | 0,9906 | **40,00** (-10,70) | 150,71 | 50 (27,33s) |
| **LightGBM** | Trước (G3.1) | 68,86 | 18,56 | 61,23 | 43,18 | 3,75% | 0,9916 | 42,66 | 152,32 | 0 (—) |
| **LightGBM** | Sau (G3.2) | **60,34** (-8,52) | 20,03 | 70,47 (+9,24) | 50,40 | 4,25% | 0,9889 | 50,43 (+7,77) | 150,62 | 50 (18,37s) |
| **Ridge Regression** | Trước (G3.1) | 55,34 | 52,26 | 46,38 | 36,59 | 5,55% | 0,9952 | -5,87 | -9,65 | 0 (—) |
| **Ridge Regression** | Sau (G3.2) | **54,66** (-0,68) | 51,31 | 50,25 (+3,87) | 40,16 | 6,17% | 0,9944 | -1,06 | -12,05 | 40 (2,30s) |

![Hình 4.3: Hiệu quả tinh chỉnh siêu tham số bằng Optuna kết hợp 5-Fold GroupKFold](../reports/figures/05_g3_2_tuning_comparison.png)
*Hình 4.3: Hiệu quả tinh chỉnh siêu tham số bằng Optuna kết hợp 5-Fold GroupKFold (`05_g3_2_tuning_comparison.png`).*

**Phân tích hiệu quả chống Overfitting và căn cứ chốt mô hình tốt nhất (`models/best_feed_model.joblib`):**
- **Cả 4 thuật toán đều cải thiện rõ rệt `5-Fold GroupKFold CV RMSE`:** `XGBoost` giảm mạnh nhất (`72,66 → 60,09 kg`, `-12,57 kg`), `LightGBM` giảm `8,52 kg` (`68,86 → 60,34 kg`), `Random Forest` giảm `2,78 kg` (`72,48 → 69,71 kg`) và `Ridge` giảm `0,68 kg`.
- **Phân tích hiện tượng dịch chuyển phân phối mùa vụ (*Temporal Covariate Shift*):** Tập Train bao gồm 15 lứa giai đoạn `01–09/2024` (độ ẩm trung bình `66,06%`, quy mô đàn `8.781–14.928` con), trong khi tập Validation chuyển sang giai đoạn mùa thu ẩm `08–11/2024` (độ ẩm trung bình nhảy lên `73,01%`, cực đại `91,2%`, quy mô đàn có lứa giảm xuống `8.193` con). Dưới tác động dịch chuyển phân phối này, `XGBoost` (`n_estimators=399`) và `LightGBM` (`n_estimators=408`) dù rất mạnh trong CV nội bộ (tháng 1–9) lại kém ổn định hơn trên tập Validation thu ẩm (`Val RMSE` tăng lên `64,74` và `70,47 kg`); tương tự `Ridge` tối ưu `alpha = 0,2126` làm `Val RMSE` tăng lên `50,25 kg` và tiếp tục dự báo âm tới **`-12,05 kg`**.
- **Vì sao chọn `Random Forest (Optuna Tuned)` làm mô hình chính thức:** Với bộ siêu tham số tối ưu **`n_estimators = 156, max_depth = 10, min_samples_split = 4, min_samples_leaf = 2, max_features = 0.6`**, cơ chế Bagging có điều chuẩn của `Random Forest` chống chịu dịch chuyển phân phối tốt nhất, cải thiện đồng bộ mọi chỉ số so với bản mặc định G3.1:
  - Giảm `Val RMSE` từ `57,60 kg` xuống **`53,09 kg`** (`-4,52 kg`, cải thiện `7,8%`);
  - Giảm `Val MAE` từ `41,74 kg` xuống **`38,47 kg`**;
  - Đạt **`Val MAPE = 3,46%`** (thấp nhất toàn bộ các mô hình) và **`Val R² = 0,9937`**;
  - Thu hẹp **`Overfit Gap` từ `34,17 kg` xuống `23,69 kg`** (giảm `10,48 kg`, tương đương **`-30,7%`**);
  - Đảm bảo **100% dự báo luôn dương** (`min_val_pred = 137,63 kg`).

## 4.5. Đánh giá chính thức trên tập Test độc lập (G4.1)

Sau khi đóng băng mô hình `models/best_feed_model.joblib` và các mô hình tham chiếu, tập Test độc lập gồm **5 lứa cuối cùng (`BATCH_021`–`BATCH_025`, 225 bản ghi, giai đoạn mùa đông `2024-10-31` → `2025-02-08`)** được mở khóa lần đầu tiên. Toàn bộ kết quả đánh giá từ `reports/g4_1_test_comparison.csv` và `reports/g4_1_test_evaluation.json` được trình bày trong **Bảng 4.4**, **Bảng 4.5** và **Bảng 4.6**.

**Bảng 4.4:** Đối chiếu hiệu năng Validation vs Tập Test độc lập của 5 mô hình đã đóng băng (`reports/g4_1_test_comparison.csv`)

| Mô hình (Đóng băng, không huấn luyện lại) | Val RMSE (kg) | Test RMSE (kg) | Dịch chuyển (Test - Val) | Test MAE (kg) | Val MAPE (%) | Test MAPE (%) | Test $R^2$ | Test Mean Bias (kg) | Test Min Pred (kg) | Số dự báo âm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Tuned — Best G3.2)** ★ | 53,09 | **49,44** | **-3,65** | **36,02** | 3,46% | **3,30%** | **0,9942** | +18,48 | **141,75** | **0** |
| **XGBoost (Tuned — G3.2)** | 64,74 | 49,92 | -14,81 | 35,69 | 4,20% | 3,62% | 0,9941 | +19,37 | 154,45 | 0 |
| **LightGBM (Tuned — G3.2)** | 70,47 | 53,72 | -16,74 | 38,75 | 4,25% | 3,71% | 0,9932 | +20,28 | 149,07 | 0 |
| **Ridge Regression (Baseline — G2.3)** | 46,38 | 48,30 | +1,91 | 37,92 | 5,55% | 6,33% | 0,9945 | -2,66 | **-27,82** | **1** |
| **Ridge Regression (Tuned — G3.2)** | 50,25 | 50,60 | +0,35 | 39,43 | 6,17% | 6,17% | 0,9939 | -3,10 | **-21,18** | **1** |

Kết quả tập Test độc lập xác nhận trọn vẹn năng lực tổng quát hóa của mô hình chốt **`Random Forest (Optuna Tuned)`**: tất cả 4 chỉ số chính đều cải thiện hơn cả tập Validation (**`Test RMSE = 49,44 kg`** giảm `3,65 kg`; **`Test MAE = 36,02 kg`** giảm `2,46 kg`; **`Test MAPE = 3,30%`** — **thấp nhất mọi mô hình**, chỉ bằng gần một nửa sai số tương đối `6,33%` của Ridge; **`Test R² = 0,9942`**; **`Max Error = 172,07 kg`**; **0 dự báo âm** với `min = 141,75 kg`). Đáng chú ý, `XGBoost (Tuned)` và `LightGBM (Tuned)` cũng phục hồi mạnh về `49,92 kg` và `53,72 kg` do khí hậu mùa đông khô mát tháng 11–02 gần với mùa xuân trong tập Train hơn so với giai đoạn thu ẩm của tập Validation, nhưng vẫn xếp sau `Random Forest (Tuned)` ở cả `Test RMSE` và `Test MAPE`.

**Bảng 4.5:** Phân rã độ chính xác của mô hình chính theo từng lứa Test (`reports/g4_1_test_evaluation.json`)

| Lứa nuôi (`batch_id`) | Chuồng | Giống gà | Quy mô đàn TB (con) | Nhiệt độ TB (°C) | THI TB | RMSE (kg) | MAE (kg) | MAPE (%) | $R^2$ | Max Error (kg) | Mean Bias (kg) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BATCH_021`** | `BARN_A` | Ross 308 | **7.865** *(ngoài miền)* | 25,23 | 73,72 | 53,01 | 41,08 | **5,14%** | 0,9876 | 129,32 | **+39,04** |
| **`BATCH_022`** | `BARN_B` | Cobb 500 | 9.110 | 23,32 | 70,89 | 45,46 | 33,30 | 3,37% | 0,9939 | 118,04 | +18,49 |
| **`BATCH_023`** | `BARN_C` | Ross 308 | 10.185 | 23,84 | 71,34 | **42,16** | **29,51** | **2,39%** | **0,9952** | 114,59 | +15,52 |
| **`BATCH_024`** | `BARN_D` | Cobb 500 | 12.829 | 22,60 | 69,55 | 58,04 | 41,33 | 2,83% | 0,9947 | 172,07 | **+6,76** |
| **`BATCH_025`** | `BARN_E` | Ross 308 | 10.157 | 22,53 | 69,29 | 46,88 | 34,85 | 2,80% | 0,9939 | 109,66 | +12,59 |

**Bảng 4.6:** Phân rã độ chính xác theo giống gà và 4 giai đoạn sinh trưởng trên tập Test (`reports/g4_1_test_evaluation.json`)

| Nhóm phân rã | Phân nhóm | Số mẫu | Lượng ăn TB thực tế (kg) | RMSE (kg) | MAE (kg) | MAPE (%) | $R^2$ | Mean Bias (kg) | Min Pred (kg) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Theo giống gà** | **Ross 308** (3 lứa) | 135 | — | **47,56** | **35,15** | 3,44% | 0,9932 | +22,38 | 141,75 |
| | **Cobb 500** (2 lứa) | 90 | — | 52,14 | 37,32 | **3,10%** | **0,9948** | +12,63 | 143,06 |
| **Theo 4 giai đoạn tuổi** | **Tuần 1 (1–7 ngày)** | 35 | 243,05 | **11,91** | **9,79** | 4,77% | 0,9798 | +3,24 | 141,75 |
| | **Tuần 2–3 (8–21 ngày)** | 70 | 759,96 | 28,17 | 21,57 | 2,86% | **0,9888** | +9,24 | 314,57 |
| | **Tuần 4–5 (22–35 ngày)** | 70 | 1.515,72 | 46,86 | 38,80 | **2,70%** | 0,9753 | +18,57 | 976,92 |
| | **Tuần 6–7 (36–45 ngày)** | 50 | 1.915,13 | 81,95 | 70,70 | 3,75% | 0,9382 | +41,94 | 1.472,42 |

Ba bộ biểu đồ 300 dpi (**Hình 4.4**, **Hình 4.5** và **Hình 4.6**) minh họa chi tiết độ khớp sát đường lý tưởng $y = x$ trong dải `±5%`, quỹ đạo dự báo bám sát từng ngày của cả 5 lứa Test và hình dạng phân phối phần dư.

![Hình 4.4: Biểu đồ phân tán Thực tế vs Dự báo trên tập Test độc lập](../reports/figures/06_test_actual_vs_predicted.png)
*Hình 4.4: Biểu đồ phân tán Thực tế vs Dự báo trên tập Test độc lập (`06_test_actual_vs_predicted.png`).*

![Hình 4.5: Quỹ đạo lượng thức ăn Thực tế vs Dự báo cho 5 lứa Test BATCH_021–BATCH_025](../reports/figures/06_test_batch_trajectories.png)
*Hình 4.5: Quỹ đạo lượng thức ăn Thực tế vs Dự báo cho 5 lứa Test `BATCH_021`–`BATCH_025` (`06_test_batch_trajectories.png`).*

![Hình 4.6: Phân phối phần dư, kiểm tra phương sai và hiệu năng theo 4 giai đoạn sinh trưởng](../reports/figures/06_test_residuals_and_stages.png)
*Hình 4.6: Phân phối phần dư, kiểm tra phương sai và hiệu năng theo 4 giai đoạn sinh trưởng (`06_test_residuals_and_stages.png`).*

## 4.6. Giải thích mô hình bằng SHAP và Phân tích lỗi dự báo (G4.2)

### 4.6.1. Giải thích tầm quan trọng và chiều tác động đặc trưng bằng SHAP

Tách riêng `preprocessor` và `RandomForestRegressor` trong `models/best_feed_model.joblib`, áp dụng `shap.TreeExplainer` trên ma trận biến đổi `225 × 24` của tập Test kết hợp **Permutation Importance (15 lần lặp)** và **Impurity Importance** cho kết quả nhất quán cao (**Bảng 4.7**, trích từ `reports/g4_2_feature_importance.csv`).

**Bảng 4.7:** Xếp hạng Top 12 đặc trưng quan trọng nhất theo SHAP, Permutation và Impurity Importance (`reports/g4_2_feature_importance.csv`)

| Hạng SHAP | Đặc trưng | Mean \|SHAP\| (kg) | Tỷ trọng SHAP (%) | Permutation RMSE Increase (kg) | Permutation Std (kg) | Impurity Share (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | `feed_lag_1` | **249,26** | **40,80%** | **+358,80** | 10,86 | 42,18% |
| **2** | `feed_rolling_mean_3d` | **220,84** | **36,15%** | **+317,36** | 9,10 | 38,78% |
| **3** | `total_biomass_kg` | **71,26** | **11,66%** | **+58,58** | 3,40 | 11,85% |
| **4** | `weight_gain_1d` | **20,25** | **3,31%** | +2,68 | 0,91 | 3,11% |
| **5** | `avg_weight_g` | 11,90 | 1,95% | +0,33 | 0,35 | 2,13% |
| **6** | `flock_size` | 10,30 | 1,69% | +2,65 | 0,81 | 0,36% |
| **7** | `temperature_c` | 5,48 | 0,90% | -1,71 | 0,91 | 0,10% |
| **8** | `optimal_temp_c` | 5,28 | 0,86% | +0,19 | 0,17 | 0,95% |
| **9** | `thi` | 4,48 | 0,73% | -2,03 | 0,97 | 0,09% |
| **10** | `temp_deviation_c` | 3,95 | 0,65% | -0,01 | 0,22 | 0,09% |
| **11** | `mortality_rate_pct` | 1,34 | 0,22% | +0,21 | 0,26 | 0,04% |
| **12** | `humidity_pct` | 1,29 | 0,21% | -0,08 | 0,26 | 0,04% |

- **Khẳng định vai trò của Feature Engineering:** Chỉ riêng **4 đặc trưng mới tạo ở G2.3** (`feed_lag_1`, `feed_rolling_mean_3d`, `total_biomass_kg`, `weight_gain_1d`) đã đóng góp tới **`91,92%`** tổng giá trị SHAP tuyệt đối và đứng đầu tuyệt đối trên cả ba phương pháp đo (**Hình 4.7**).
- **Kiểm chứng quy luật sinh học – stress nhiệt trên SHAP Dependence (`Hình 4.8`):** Giá trị SHAP của `total_biomass_kg` tăng đơn điệu mượt mà từ `-160 kg` đến `+140 kg` theo quy mô sinh khối. Ở biểu đồ `thi`, ngay khi chỉ số `THI` vượt qua vùng chuyển tiếp `75–78`, giá trị SHAP chuyển mạnh sang miền **âm (`-2,5` đến `-5,2 kg`)**; đồng thời `temp_deviation_c` có đường hồi quy dốc âm rõ rệt (**`slope = -0,53 kg/°C`**). Điều này chứng minh mô hình đã học đúng cơ chế sinh lý giảm ăn khi trời nóng và tăng ăn sinh nhiệt khi trời mát.

![Hình 4.7: Giải thích mô hình bằng SHAP Bar Plot Top 12 và SHAP Beeswarm Plot](../reports/figures/07_shap_summary_importance.png)
*Hình 4.7: Giải thích mô hình bằng SHAP Bar Plot Top 12 và SHAP Beeswarm Plot (`07_shap_summary_importance.png`).*

![Hình 4.8: Biểu đồ SHAP Dependence cho tổng sinh khối đàn, chỉ số THI và độ lệch nhiệt độ](../reports/figures/07_shap_dependence_analysis.png)
*Hình 4.8: Biểu đồ SHAP Dependence cho tổng sinh khối đàn, chỉ số THI và độ lệch nhiệt độ (`07_shap_dependence_analysis.png`).*

### 4.6.2. Phân tích Top 10 sai số lớn nhất và 5 nhóm nguyên nhân kỹ thuật

Từ `reports/g4_2_top_errors.csv` và `reports/g4_2_analysis_summary.json`, **Bảng 4.8** trích dẫn chi tiết các trường hợp sai số cực đại theo cả đơn vị tuyệt đối (`kg`) và phần trăm (`%`), còn **Bảng 4.9** và **Hình 4.9** định lượng 5 nhóm nguyên nhân gốc rễ trên toàn bộ 225 mẫu Test.

**Bảng 4.8:** Top 10 mẫu sai số tuyệt đối (`kg`) và Top 10 mẫu sai số phần trăm (`%`) trên tập Test (`reports/g4_2_top_errors.csv`)

| Hạng | Top 10 Sai số tuyệt đối (`abs_error_kg`) | Actual → Pred (Sai số kg / %) | Top 10 Sai số phần trăm (`pct_error`) | Actual → Pred (Sai số % / kg) |
| :---: | :--- | :---: | :--- | :---: |
| 1 | `BATCH_024` (Ngày 42, Cobb 500, 12.650 con) | 2.511,5 → 2.683,5 (**172,1 kg** / 6,85%) | `BATCH_021` (Ngày 2, Ross 308, 7.991 con, THI 85,6) | 129,1 → 155,8 (**20,70%** / 26,7 kg) |
| 2 | `BATCH_024` (Ngày 44, Cobb 500, 12.624 con) | 2.494,8 → 2.635,2 (**140,4 kg** / 5,63%) | `BATCH_021` (Ngày 1, Ross 308, 8.006 con, lag=0) | 118,0 → 141,8 (**20,17%** / 23,8 kg) |
| 3 | `BATCH_024` (Ngày 45, Cobb 500, 16,5°C) | 2.520,4 → 2.655,4 (**135,0 kg** / 5,36%) | `BATCH_021` (Ngày 3, Ross 308, 7.976 con) | 157,2 → 178,3 (**13,44%** / 21,1 kg) |
| 4 | `BATCH_021` (Ngày 45, Ross 308, 7.706 con) | 1.470,3 → 1.599,6 (**129,3 kg** / 8,80%) | `BATCH_022` (Ngày 1, Cobb 500, 9.275 con, lag=0) | 126,2 → 143,1 (**13,38%** / 16,9 kg) |
| 5 | `BATCH_021` (Ngày 44, Ross 308, 7.715 con) | 1.502,7 → 1.622,2 (**119,5 kg** / 7,95%) | `BATCH_022` (Ngày 17, Cobb 500, 9.145 con) | 815,1 → 898,5 (**10,23%** / 83,4 kg) |
| 6 | `BATCH_022` (Ngày 43, Cobb 500, 8.968 con) | 1.831,6 → 1.949,6 (**118,0 kg** / 6,44%) | `BATCH_021` (Ngày 18, Ross 308, 7.897 con) | 747,3 → 816,5 (**9,26%** / 69,2 kg) |
| 7 | `BATCH_023` (Ngày 35, Ross 308, 16,4°C) | 1.871,3 → 1.756,7 (**114,6 kg** / 6,12%) | `BATCH_021` (Ngày 45, Ross 308, 7.706 con) | 1.470,3 → 1.599,6 (**8,80%** / 129,3 kg) |
| 8 | `BATCH_023` (Ngày 36, Ross 308, 17,6°C) | 1.799,5 → 1.911,9 (**112,5 kg** / 6,25%) | `BATCH_021` (Ngày 44, Ross 308, 7.715 con) | 1.502,7 → 1.622,2 (**7,95%** / 119,5 kg) |
| 9 | `BATCH_024` (Ngày 23, Cobb 500, 12.838 con) | 1.582,5 → 1.694,3 (**111,8 kg** / 7,06%) | `BATCH_022` (Ngày 27, Cobb 500, 9.091 con) | 1.364,9 → 1.469,0 (**7,62%** / 104,0 kg) |
| 10 | `BATCH_025` (Ngày 37, Ross 308, 10.073 con) | 1.806,0 → 1.915,6 (**109,7 kg** / 6,07%) | `BATCH_021` (Ngày 4, Ross 308, 7.972 con, THI 87,1) | 186,1 → 199,7 (**7,32%** / 13,6 kg) |

**Bảng 4.9:** Thống kê phân nhóm 5 nguyên nhân gây lỗi dự báo trên toàn tập Test (`reports/g4_2_analysis_summary.json`)

| Nhóm nguyên nhân gây lỗi | Số mẫu | Tỷ trọng Test (%) | RMSE (kg) | MAE (kg) | MAPE (%) | Mean Bias (kg) | Max Error (kg) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Giai đoạn cuối xuất chuồng (Tuần 6–7, lượng ăn lớn)** | 40 | 17,78% | **81,22** | 70,04 | 3,46% | +34,39 | 172,07 |
| **Ngoại suy quy mô đàn (`flock_size` ngoài miền Train)** | 44 | 19,56% | **53,49** | 41,47 | **4,80%** | **+39,38** | 129,32 |
| **Dao động sinh học bình thường** | 83 | 36,89% | 36,48 | 28,51 | 2,57% | +15,16 | 111,76 |
| **Biến động thời tiết / Stress nhiệt hoặc lạnh** | 53 | 23,56% | 30,36 | 19,99 | 2,66% | -4,60 | 114,59 |
| **Khởi động ngày đầu (`age_days == 1, feed_lag_1 = 0`)** | 5 | 2,22% | 13,36 | 10,19 | **7,96%** | +7,10 | 23,80 |

![Hình 4.9: Phân tích nguyên nhân sai số dự báo theo quy mô đàn, tuổi gà/THI và 5 nhóm nguyên nhân](../reports/figures/07_error_analysis_breakdown.png)
*Hình 4.9: Phân tích nguyên nhân sai số dự báo theo quy mô đàn, tuổi gà/THI và 5 nhóm nguyên nhân (`07_error_analysis_breakdown.png`).*

Phân tích lỗi chỉ ra ba điểm nút kỹ thuật giá trị: (1) toàn bộ 45 bản ghi của `BATCH_021` có `flock_size = 7.706–8.006` con nằm **dưới biên tối thiểu `8.781` con của tập Train**, khiến các nút lá Random Forest chặn sàn và tạo độ lệch dương `+39,38 kg/ngày` (chiếm **6/10** mẫu `pct_error` lớn nhất); (2) ở ngày tuổi 1 (`age_days == 1`), việc khởi tạo `feed_lag_1 = 0.0` gây sai số khởi động lạnh (`MAPE = 7,96%`, đỉnh `20,17%` ở `BATCH_021` ngày 1 và `13,38%` ở `BATCH_022` ngày 1); (3) ở giai đoạn cuối `Tuần 6–7` (`9/10` mẫu `abs_error_kg` lớn nhất), tổng lượng cám lên tới `1.500–2.520 kg/ngày` kèm các ngày rét `16,4–18,9°C` làm sai số tuyệt đối tăng (`RMSE = 81,22 kg`), dù sai số tương đối vẫn giữ ổn định ở `3,46%`.

## 4.7. Kết quả kiểm thử tự động và vận hành ứng dụng Web Demo

Hệ thống được kiểm chứng toàn diện qua **33 bài kiểm thử tự động** bằng `pytest` (lưu tại `reports/g4_2_test_execution_log.txt`, chạy gần nhất lúc `2026-12-07 16:03:28 +07:00`: **`33 passed in 7.87s`**, tỷ lệ đạt **100%**):
- `tests/test_data_pipeline.py` (**10 tests**): Xác nhận sinh dữ liệu, làm sạch `0` missing, cô lập nội suy giữa các `batch_id`, chống rò rỉ tương lai ở `feed_lag_1`/`feed_rolling_mean_3d`, chia tập rời nhau theo thời gian, độ chính xác khớp `100%` (`atol=1e-12`) khi lưu/tải `.joblib` và cải thiện hiệu năng G3.2.
- `tests/test_evaluator.py` (**7 tests**): Xác nhận công thức toán học chính xác cho `RMSE`, `MAE`, `MAPE`, `R²`, `evaluate_train_val` và tính toàn vẹn của 3 tệp báo cáo G4.1 trên đúng `225` dòng Test.
- `tests/test_predictor.py` (**5 tests**): Xác nhận **nhất quán tuyệt đối Train-Serving trên 19/19 đặc trưng**, phân loại đúng 4 mức `THI` và hoạt động của `predict_batch` ở cả chế độ có lag lẫn dự báo đệ quy không lag.
- `tests/test_scenarios.py` (**11 tests**, gồm **10 kịch bản nhập liệu mới và biên** như **Bảng 4.10** + kiểm tra đầy đủ tệp báo cáo/biểu đồ G4.2).

**Bảng 4.10:** Tổng hợp kết quả kiểm thử 10 kịch bản nhập liệu mới và biên (`tests/test_scenarios.py`)

| STT | Tên kịch bản kiểm thử | Đầu vào tiêu biểu | Kỳ vọng kiểm chứng | Kết quả |
| :---: | :--- | :--- | :--- | :---: |
| 1 | `test_scenario_01_day1_new_chicks` | `age_days=1`, `feed_lag_1=0.0`, 11.000 con | Dự báo dương, `weight_gain_1d=0.0`, không `NaN` | **PASSED** |
| 2 | `test_scenario_02_day7_ross308_standard` | `age_days=7`, Ross 308, `178 g`, `29,5°C` | Dự báo `> 250 kg`, sát định mức chuẩn `< 35%` | **PASSED** |
| 3 | `test_scenario_03_day35_cobb500_cool` | `age_days=35`, Cobb 500, `22°C`, `60% RH` | `THI < 72` (`Bình thường`, xanh lá), dự báo `> 1.400 kg` | **PASSED** |
| 4 | `test_scenario_04_day45_pre_harvest` | `age_days=45` vs `age_days=7`, 11.000 con | Ngày 45 cao hơn gấp `> 4` lần ngày 7 (`> 1.700 kg`) | **PASSED** |
| 5 | `test_scenario_05_extreme_heatwave_alert` | `38,0°C`, độ ẩm `85,0%`, `age_days=34` | `THI >= 84` (`Nguy hiểm`, đỏ), có cảnh báo `KHẨN CẤP` | **PASSED** |
| 6 | `test_scenario_06_winter_cold_week1` | `16,0°C`, độ ẩm `65%`, `age_days=5` | `temp_deviation_c < -10°C`, dự báo vẫn dương hợp lý | **PASSED** |
| 7 | `test_scenario_07_small_vs_large_flock` | `flock_size=5.000` vs `15.000` (ngày 28) | Đơn điệu: `pred_15000 > pred_5000 > 0` | **PASSED** |
| 8 | `test_scenario_08_ross308_vs_cobb500` | Cùng điều kiện ngày 30 cho 2 giống | Cả hai dự báo dương, định mức tham chiếu phân biệt đúng | **PASSED** |
| 9 | `test_scenario_09_batch_csv_nans_unknown_barn` | Batch 45 ngày có `NaN` cảm biến/lag & `BARN_Z` | Xử lý êm không crash, `0 NaN`, dự báo luôn `> 0` | **PASSED** |
| 10 | `test_scenario_10_invalid_inputs_value_error` | `flock_size=-100`, `age_days=0`, `RH=120%`, thiếu cột | Ném ngoại lệ `ValueError` kèm thông báo tiếng Việt | **PASSED** |

Bên cạnh bộ `pytest`, ứng dụng Web Demo (`app/streamlit_app.py`) đã được kiểm chứng bằng `streamlit.testing.v1.AppTest` tương tác đủ 3 Tab (chuyển kịch bản nắng nóng `37°C` cho dự báo giảm xuống `1.613,87 kg` và cảnh báo đỏ; chạy dự báo 45 ngày trên `data/sample_demo_upload.csv` cho tổng `55.467,4 kg`, trung bình `1.232,6 kg/ngày` và `25/45` ngày cảnh báo THI; chuyển bảng Top 10 lỗi ở Tab 3) đạt **0 exception, 0 error, 0 cảnh báo**, đồng thời khởi chạy thành công máy chủ headless `streamlit run app/streamlit_app.py --server.headless true` và chạy chuẩn lệnh `python run_pipeline.py --help`.

---


# CHƯƠNG 5: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 5.1. Những kết quả đạt được

Đồ án Cơ sở 2 với đề tài **"Xây dựng hệ thống dự báo lượng thức ăn tiêu thụ trong trang trại gà"** đã hoàn thành trọn vẹn cả 5 giai đoạn từ thiết kế nền tảng, xây dựng dữ liệu, tiền xử lý, huấn luyện – tối ưu mô hình, đánh giá độc lập, giải thích tính minh bạch cho đến đóng gói ứng dụng Web Demo và kiểm thử tự động. Đối chiếu trực tiếp với bốn mục tiêu cốt lõi đặt ra ở Mục 1.2, các kết quả định lượng đạt được như sau (**Bảng 5.1**):

1. **Xây dựng thành công pipeline Khoa học Dữ liệu khép kín và triệt tiêu rò rỉ dữ liệu:** Dự án tổ chức mã nguồn theo kiến trúc lập trình hướng đối tượng (OOP) rõ ràng (`src/config.py`, `src/data_generator.py`, `src/data_processor.py`, `src/model_trainer.py`, `src/evaluator.py`, `src/predictor.py`) trên bộ dữ liệu `1.125` bản ghi (`25` lứa × `45` ngày, `5` chuồng, `2` giống Ross 308 và Cobb 500). Quy trình làm sạch 2 tầng (ngưỡng vật lý + IQR theo tuần tuổi) kết hợp nội suy tuyến tính cô lập hoàn toàn theo từng `batch_id` đã xử lý sạch `11` ngoại lai và `112` giá trị khuyết thiếu (tổng `123` ô dữ liệu), đưa tỷ lệ khuyết thiếu về **`0%`** mà vẫn bảo toàn nguyên vẹn `1.125` dòng chuỗi ngày. Bước Feature Engineering bổ sung `10` đặc trưng sinh học – môi trường – chuỗi thời gian nhân quả (khởi tạo ngày tuổi 1 tường minh bằng `0.0`, tuyệt đối không dùng `bfill()`), kết hợp chia tập cố định theo trình tự thời gian lứa nuôi (`15` lứa Train — `675` dòng, `5` lứa Validation — `225` dòng, `5` lứa Test khóa kín — `225` dòng) và đóng gói `ColumnTransformer` bên trong `sklearn.pipeline.Pipeline` chỉ `fit` trên tập Train.
2. **Đạt độ chính xác cao, kiểm soát tốt Overfitting và vượt qua kiểm định tập Test độc lập:** Kỹ thuật trích xuất đặc trưng mang lại bước nhảy vọt quyết định khi giảm `Val RMSE` của mô hình `Ridge Regression` từ `157,21 kg` xuống `46,38 kg` (**giảm 70,5%**). Qua so sánh 5 thuật toán và tinh chỉnh siêu tham số bằng **Optuna (`TPESampler`, 185 trials × 5 folds = 925 lần huấn luyện)** trên **`GroupKFold(n_splits=5)`**, mô hình **`Random Forest (Optuna Tuned)`** (`n_estimators=156, max_depth=10, min_samples_split=4, min_samples_leaf=2, max_features=0.6`) đã giảm mạnh khoảng cách quá khớp **`Overfit Gap` từ `34,17 kg` xuống `23,69 kg` (`-30,7%`)**. Khi mở khóa đánh giá một lần duy nhất trên **tập Test độc lập (`BATCH_021`–`BATCH_025`, 225 dòng mùa đông)**, mô hình chốt đạt **`Test RMSE = 49,44 kg`**, **`Test MAE = 36,02 kg`**, **`Test MAPE = 3,30%`** (thấp nhất trong toàn bộ 5 mô hình đối chiếu), **`Test R² = 0,9942`** và **0 dự báo âm** (`min = 141,75 kg`), khắc phục triệt để hạn chế dự báo âm phi vật lý (`-27,82 kg`) của hồi quy tuyến tính.
3. **Chứng minh tính minh bạch sinh học bằng SHAP và bóc tách rõ nguyên nhân sai số:** Phân tích `shap.TreeExplainer` đối chiếu với `Permutation Importance` khẳng định Top 4 đặc trưng mới tạo ở G2.3 (`feed_lag_1` `40,80%`, `feed_rolling_mean_3d` `36,15%`, `total_biomass_kg` `11,66%`, `weight_gain_1d` `3,31%`) đóng góp **`91,92%`** tổng sức mạnh giải thích của mô hình. Biểu đồ SHAP Dependence xác nhận mô hình học đúng quy luật sinh lý giảm ăn khi stress nhiệt (`THI >= 78`, độ dốc `temp_deviation_c` bằng `-0,53 kg/°C`). Đồng thời, phân tích lỗi định lượng đã nhận diện chính xác 5 nhóm nguyên nhân sai số làm cơ sở khoa học cho việc cải tiến mô hình.
4. **Hoàn thiện sản phẩm ứng dụng Web Demo, đóng gói tái lập và kiểm thử tự động 100%:** Hệ thống được triển khai thành ứng dụng Web Demo 3 Tab trực quan bằng **Streamlit** (`app/streamlit_app.py`) bảo đảm nhất quán tuyệt đối giữa huấn luyện và dự báo trên `19/19` đặc trưng, tích hợp hệ thống cảnh báo 4 cấp `THI` kèm khuyến nghị kỹ thuật, hỗ trợ upload CSV dự báo hàng loạt và đồng bộ trực tiếp toàn bộ số liệu cùng **16 biểu đồ 300 dpi** từ `reports/`. Dự án được đóng gói gọn nhẹ với công cụ tái lập một lệnh `run_pipeline.py`, bộ kịch bản `setup_env.bat` / `run_demo.bat`, kịch bản quay video demo, **7 Jupyter Notebook** đã thực thi trọn vẹn và bộ kiểm thử tự động **`33/33` bài test `pytest` đạt 100%** (bao gồm 10 kịch bản biên) cộng kiểm thử giao diện `AppTest` đạt `0` lỗi.

**Bảng 5.1:** Đối chiếu kết quả đạt được so với 4 mục tiêu đề ra ở Chương 1

| Mục tiêu (Chương 1) | Sản phẩm & Cơ chế đã triển khai | Chỉ số định lượng xác minh thực tế | Mức độ hoàn thành |
| :--- | :--- | :--- | :---: |
| **1. Pipeline KH Dữ liệu khép kín & chống rò rỉ** | `FeedDataProcessor` (làm sạch 2 tầng + nội suy theo `batch_id`), 10 đặc trưng nhân quả, `Chronological Batch Split`, `Pipeline(ColumnTransformer)` | `1.125` dòng sạch (`0` missing, `11` ngoại lai đã xử lý); `675 / 225 / 225` dòng rời nhau; vượt qua 10/10 unit test chống rò rỉ | **Hoàn thành 100%** |
| **2. Huấn luyện, đối sánh & tối ưu mô hình hồi quy** | 5 thuật toán (`Ridge`, `RF`, `XGB`, `LGBM`, `GBM`), Optuna + `GroupKFold(5)`, khóa kín tập Test đến G4.1 | FE giảm `Val RMSE` **-70,5%**; Optuna giảm `Overfit Gap` **-30,7%**; Test: **`RMSE = 49,44 kg`**, **`MAE = 36,02 kg`**, **`MAPE = 3,30%`**, **`R² = 0,9942`**, **`0` dự báo âm** | **Hoàn thành 100%** |
| **3. Giải thích SHAP & phân tích lỗi chuyên sâu** | `RegressionEvaluator` (`TreeExplainer`, `Permutation Importance`, phân nhóm Top 10 lỗi theo `kg` & `%`) | Top 4 đặc trưng mới chiếm **`91,92%`** SHAP; xác minh giảm ăn khi `THI >= 78` (`-0,53 kg/°C`); phân rã định lượng 5 nhóm nguyên nhân lỗi | **Hoàn thành 100%** |
| **4. Ứng dụng Web Demo, đóng gói & kiểm thử** | `FeedPredictor` (Train-Serving Consistency), Streamlit 3 Tab, `run_pipeline.py`, `setup_env.bat`, `run_demo.bat`, 7 Notebooks, 16 biểu đồ | **`33/33` pytest PASSED (`7,87s`)** gồm 10 kịch bản biên; Streamlit `AppTest` **0 lỗi / 0 cảnh báo**; đồng bộ trực tiếp toàn bộ báo cáo | **Hoàn thành 100%** |

## 5.2. Hạn chế còn tồn tại

Bên cạnh các kết quả tích cực đã đạt được, đánh giá khách quan từ số liệu thực nghiệm Chương 4 chỉ ra bốn hạn chế kỹ thuật cần ghi nhận thẳng thắn:

1. **Hạn chế về nguồn dữ liệu mô phỏng so với vận hành trang trại thực địa:** Dù tập dữ liệu `1.125` bản ghi đã được hiệu chuẩn chặt chẽ theo đường cong sinh trưởng Gompertz của giống Ross 308 và Cobb 500, tích hợp hiệu ứng stress nhiệt theo THI, biến thiên thời tiết bốn mùa và tỷ lệ lỗi cảm biến/ngoại lai thực tế, dữ liệu mô phỏng vẫn chưa thể bao hàm trọn vẹn các sự kiện đột biến bất định ngoài thực tế sản xuất như dịch bệnh bùng phát cục bộ (cầu trùng, viêm đường hô hấp mãn tính CRD, cúm gia cầm), phản ứng bỏ ăn sau lịch tiêm vắc-xin, thay đổi công thức/nhà cung cấp cám giữa lứa, hay sự cố hỏng hệ thống máng ăn và đường nước uống.
2. **Giới hạn ngoại suy của mô hình cây quyết định đối với quy mô đàn ngoài miền huấn luyện:** Các mô hình dựa trên cây quyết định như `Random Forest` đưa ra dự báo bằng trung bình nhãn mục tiêu tại các nút lá, do đó bị ràng buộc chặt trong miền giá trị đã quan sát ở tập Train. Khi lứa Test `BATCH_021` có quy mô đàn `7.706–8.006` con — thấp hơn biên tối thiểu `8.781` con của tập Train — các nút lá tạo hiệu ứng chặn sàn khiến mô hình dự báo cao hơn thực tế một cách có hệ thống (`Mean Bias = +39,04 kg/ngày` trên toàn lứa `BATCH_021`, `Mean Bias = +39,38 kg/ngày` và `MAPE = 4,80%` trên nhóm ngoại suy, đóng góp `6/10` trường hợp sai số phần trăm cao nhất).
3. **Sai số khởi động lạnh ở ngày tuổi thứ 1 (`Cold-start Day 1`):** Để bảo đảm nguyên tắc tuyệt đối không rò rỉ nhãn tương lai, hệ thống khởi tạo `feed_lag_1 = 0.0`, `feed_rolling_mean_3d = 0.0` và `weight_gain_1d = 0.0` tại `age_days == 1`. Vì `feed_lag_1` và `feed_rolling_mean_3d` nắm giữ tới `76,95%` tổng tầm quan trọng SHAP, sự vắng mặt lịch sử ở ngày đầu tiên làm `MAPE` của 5 mẫu ngày 1 tăng lên `7,96%` (cục bộ đạt `20,17%` ở `BATCH_021` ngày 1 và `13,38%` ở `BATCH_022` ngày 1), cao hơn rõ rệt so với mức `2,70%–2,86%` của giai đoạn giữa lứa.
4. **Phạm vi dự báo đơn bước và biên độ sai số tuyệt đối giai đoạn xuất chuồng:** Mô hình hiện tối ưu cho tầm nhìn dự báo 1 ngày kế tiếp (dựa trên lượng ăn thực tế ngày hôm qua). Ở chế độ dự báo nhiều ngày liên tiếp không có dữ liệu lag thực tế (dự báo đệ quy trong `predict_batch`), sai số nhỏ ở những ngày đầu có thể tích lũy dần qua chuỗi ngày. Ngoài ra, vào giai đoạn cuối lứa (`Tuần 6–7`, ngày `36–45`), khi lượng ăn toàn chuồng tăng lên `1.500–2.520 kg/ngày` kèm các đợt rét mùa đông (`16,4–18,9°C`), sai số tuyệt đối vẫn ở mức `RMSE = 81,95 kg` (`Max Error = 172,07 kg`), nên thực tế quản lý kho vẫn cần duy trì mức dự trữ an toàn khoảng `5%–7%`.

## 5.3. Hướng phát triển trong tương lai

Từ các hạn chế đã bóc tách định lượng ở Mục 5.2, đề tài đề xuất lộ trình nâng cấp gồm năm hướng nghiên cứu và phát triển kỹ thuật cụ thể nhằm đưa hệ thống tiến gần hơn tới môi trường sản xuất thương mại:

1. **Chuẩn hóa biến mục tiêu sang định mức theo cá thể (`g/con/ngày`) để giải quyết triệt để giới hạn ngoại suy quy mô đàn:** Thay vì huấn luyện mô hình dự báo trực tiếp tổng lượng cám toàn chuồng $Y = \text{feed\_consumption\_kg}$, chuyển đổi biến mục tiêu sang lượng tiêu thụ chuẩn hóa trên mỗi đầu con (vốn bất biến theo quy mô chuồng và chỉ phụ thuộc vào tuổi, giống, trọng lượng và vi khí hậu):

$$y_{\text{bird}} = \frac{\text{feed\_consumption\_kg} \times 1000}{\text{flock\_size}} \quad (\text{g/con/ngày})$$

Khi suy luận cho một chuồng bất kỳ, tổng lượng cám được tái tạo chính xác qua phép nhân tường minh:

$$\hat{Y} = \frac{\hat{y}_{\text{bird}} \times \text{flock\_size}}{1000} \quad (\text{kg/ngày})$$

Cách tiếp cận này kết hợp ưu thế học quan hệ phi tuyến của `Random Forest` / `GBDT` với tính tỷ lệ tuyến tính chính xác theo `flock_size`, loại bỏ hoàn toàn hiện tượng chặn sàn như trên `BATCH_021` và cho phép mô hình tổng quát hóa mượt mà từ chuồng nhỏ vài nghìn con đến trại công nghiệp hàng trăm nghìn con.

2. **Khắc phục bài toán khởi động lạnh ngày tuổi thứ 1 và làm giàu đặc trưng vận hành:** Bổ sung đặc trưng tham chiếu định mức sinh học đầu ngày (`expected_std_feed_kg` tính từ bảng chuẩn Aviagen/Cobb theo giống và tuổi) hoặc tách nhánh mô hình chuyên biệt cho `age_days == 1` (không dùng biến lag bằng `0`) nhằm kéo `MAPE` ngày đầu từ `7,96%` về quanh mức `3%`. Khi kết nối dữ liệu trang trại thực, bổ sung thêm các biến phân loại sự kiện quản lý như *giai đoạn cám* (Starter / Grower / Finisher), *lịch tiêm vắc-xin*, *mật độ nuôi* ($\text{con/m}^2$) và *tốc độ gió quạt thông gió*.
3. **Tích hợp cảm biến IoT thời gian thực và cảnh báo tự động đa kênh:** Mở rộng lớp thu thập dữ liệu bằng giao thức **MQTT** hoặc **REST API** kết nối trực tiếp tới mạng lưới cảm biến chuồng trại thông minh: cảm biến nhiệt độ – độ ẩm – nồng độ khí độc ($\text{NH}_3, \text{CO}_2$), cảm biến tải trọng (*load-cell*) gắn dưới bồn chứa silo cám tự động ghi nhận `feed_lag_1` chính xác từng giờ, đồng hồ đo lưu lượng nước uống và cân sàn tự động đo trọng lượng trung bình đàn. Tích hợp bộ kích hoạt cảnh báo tự động qua **Zalo OA / Telegram / Email** ngay khi `THI >= 78` hoặc khi lượng tiêu thụ thực tế đo từ silo sụt giảm bất thường vượt quá `10%` so với đường dự báo — biến hệ thống thành công cụ phát hiện sớm dịch bệnh và sự cố thiết bị.
4. **Mở rộng sang dự báo đa bước (Multi-step Forecasting 3–7 ngày) kèm khoảng tin cậy:** Khi tích lũy đủ dữ liệu thực địa dài hạn (từ hàng trăm lứa nuôi thực tế trở lên), tích hợp dữ liệu dự báo thời tiết ngắn hạn từ API khí tượng 3–7 ngày tới để xây dựng bài toán dự báo đa bước (*Direct Multi-step* hoặc các kiến trúc học sâu chuỗi thời gian như **LSTM** và **Temporal Fusion Transformer — TFT**). Đồng thời áp dụng hồi quy phân vị (*Quantile Regression*) hoặc *Conformal Prediction* để cung cấp dải dự báo tin cậy `90%` (`[P5, P95]`), hỗ trợ trực tiếp bộ phận thu mua lập lịch điều phối xe giao cám theo tuần.
5. **Sản phẩm hóa theo quy chuẩn MLOps và triển khai Đám mây:** Tách lớp suy luận `FeedPredictor` thành dịch vụ API độc lập bằng **FastAPI**, đóng gói toàn bộ hệ thống (API + Streamlit UI + cơ sở dữ liệu lịch sử PostgreSQL/TimescaleDB) trong **Docker / Docker Compose**, thiết lập quy trình kiểm thử tích hợp liên tục **CI/CD** (tự động chạy trọn bộ 33 bài test `pytest` mỗi lần cập nhật mã nguồn) và tích hợp bộ giám sát dịch chuyển dữ liệu (*Data Drift & Model Performance Monitoring*) nhằm tự động khuyến nghị tái huấn luyện định kỳ khi khí hậu hoặc bộ giống thương phẩm thay đổi.

---

# TÀI LIỆU THAM KHẢO

[1] Aviagen (2022). *Ross 308 / Ross 308 FF Broiler Performance Objectives*. Aviagen Group, Huntsville, AL, USA. Truy cập tại: https://aviagen.com/

[2] Cobb-Vantress (2022). *Cobb500 Broiler Performance & Nutrition Supplement*. Cobb-Vantress Inc., Siloam Springs, AR, USA. Truy cập tại: https://www.cobb-vantress.com/

[3] Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32. DOI: 10.1023/A:1010933404324.

[4] Friedman, J. H. (2001). *Greedy Function Approximation: A Gradient Boosting Machine*. The Annals of Statistics, 29(5), 1189–1232. DOI: 10.1214/aos/1013203451.

[5] Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16), 785–794. DOI: 10.1145/2939672.2939785.

[6] Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. Advances in Neural Information Processing Systems (NeurIPS 2017), 30, 3146–3154.

[7] Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework*. Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '19), 2623–2631. DOI: 10.1145/3292500.3330701.

[8] Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. Advances in Neural Information Processing Systems (NeurIPS 2017), 30, 4765–4774.

[9] Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). *From Local Explanations to Global Understanding with Explainable AI for Trees*. Nature Machine Intelligence, 2(1), 56–67. DOI: 10.1038/s42256-019-0138-9.

[10] Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.

[11] Tao, X., & Xin, H. (2003). *Acute Synergistic Effects of Air Temperature, Humidity, and Velocity on Homeostasis of Market-Size Broilers*. Transactions of the ASAE, 46(2), 491–497; và tài liệu kỹ thuật khung ứng dụng Streamlit (https://docs.streamlit.io/).

---

# PHỤ LỤC

## Phụ lục A: Danh mục Jupyter Notebooks, công cụ tái lập pipeline và kịch bản đóng gói Demo

Toàn bộ kết quả phân tích, bảng biểu và 16 biểu đồ 300 dpi trong báo cáo đều có thể tái lập 100% từ kho mã nguồn của dự án thông qua 7 Jupyter Notebook đã được thực thi và công cụ CLI một lệnh:

- **Bộ 7 Jupyter Notebooks (thư mục `notebooks/`):**
  1. `notebooks/01_EDA.ipynb`: Phân tích khám phá dữ liệu thô (`1.125` dòng), phát hiện giá trị khuyết thiếu, ngoại lai, quy luật sinh trưởng và sinh 6 biểu đồ `01_eda_*.png`.
  2. `notebooks/02_preprocessing.ipynb`: Minh họa trực quan pipeline làm sạch ngoại lai 2 tầng, nội suy cô lập `batch_id` và xuất biểu đồ `02_cleaning_before_after.png`.
  3. `notebooks/03_feature_engineering_baseline.ipynb`: Trích xuất 10 đặc trưng mới, xác minh không rò rỉ dữ liệu, chia tập cố định và chạy mốc Baseline (`03_baseline_performance.png`).
  4. `notebooks/04_model_training_comparison.ipynb`: Đối sánh 5 thuật toán ở tham số mặc định chuẩn, phân tích Overfitting và sai số theo tuần tuổi (`04_g3_1_model_comparison.png`).
  5. `notebooks/05_hyperparameter_tuning.ipynb`: Tinh chỉnh siêu tham số Optuna với `GroupKFold(5)`, phân tích dịch chuyển phân phối và chốt `models/best_feed_model.joblib` (`05_g3_2_tuning_comparison.png`).
  6. `notebooks/06_test_evaluation.ipynb`: Mở khóa đánh giá một lần duy nhất trên 5 lứa Test độc lập (`BATCH_021`–`BATCH_025`) và xuất 3 biểu đồ `06_test_*.png`.
  7. `notebooks/07_shap_error_analysis.ipynb`: Tính giá trị SHAP (`TreeExplainer`), Permutation Importance, phân tích Top 10 lỗi và xuất 3 biểu đồ `07_*.png`.
- **Công cụ tái lập & đóng gói khởi chạy nhanh (Windows):**
  - Cài đặt môi trường tự động bằng một cú nhấp: `setup_env.bat` (tạo `.venv`, cài toàn bộ gói trong `requirements.txt`).
  - Tái lập toàn bộ pipeline từ sinh dữ liệu đến G4.2: `python run_pipeline.py` (hỗ trợ các cờ `--skip-data-gen`, `--skip-tuning`, `--trials`, `--run-tests`).
  - Khởi chạy Web Demo Streamlit bằng một cú nhấp: `run_demo.bat` (mở trình duyệt tại `http://localhost:8501`).
  - Dữ liệu mẫu upload cho Tab 2: `data/sample_demo_upload.csv` (`45` ngày nuôi có chứa kịch bản nắng nóng để trình diễn cảnh báo THI).
  - Kịch bản quay Video minh họa chi tiết (3–5 phút): `docs/G4.3_video_demo_script.md`.

## Phụ lục B: Cấu hình siêu tham số mô hình chốt và nhật ký kiểm thử tự động

### B.1. Trích xuất cấu hình mô hình tốt nhất (`models/model_metadata.json`)

```json
{
  "best_model_name": "Random Forest",
  "model_key": "random_forest",
  "selection_criteria": "Biologically positive forecasts (min_val_pred > 0) ranked by composite score (0.45 * Val_RMSE + 0.30 * Val_MAPE + 0.25 * CV_RMSE).",
  "cv_strategy": "GroupKFold(n_splits=5, group='batch_id')",
  "best_params": {
    "n_estimators": 156,
    "max_depth": 10,
    "min_samples_split": 4,
    "min_samples_leaf": 2,
    "max_features": 0.6,
    "random_state": 42,
    "n_jobs": -1
  },
  "metrics": {
    "cv_rmse": 69.7059,
    "train_rmse": 29.3932,
    "train_mae": 20.0466,
    "train_mape": 1.5574,
    "train_r2": 0.9983,
    "val_rmse": 53.0857,
    "val_mae": 38.4718,
    "val_mape": 3.4643,
    "val_r2": 0.9937,
    "overfit_gap_rmse": 23.6925,
    "min_val_pred": 137.63
  }
}
```

### B.2. Trích xuất nhật ký kiểm thử tự động `33/33` test đạt 100% (`reports/g4_2_test_execution_log.txt`)

```text
=== G4.2 & G4.3 FINAL TEST EXECUTION LOG ===
Timestamp: 2026-12-07 16:03:28 +07:00
Command: .\.venv\Scripts\python.exe -m pytest -v --durations=10
platform win32 -- Python 3.12.10, pytest-9.2.0, pluggy-1.7.0
collecting ... collected 33 items

tests/test_data_pipeline.py (10/10 PASSED)
tests/test_evaluator.py     ( 7/7  PASSED)
tests/test_predictor.py     ( 5/5  PASSED)
tests/test_scenarios.py     (11/11 PASSED)

============================= 33 passed in 7.87s ==============================
```
