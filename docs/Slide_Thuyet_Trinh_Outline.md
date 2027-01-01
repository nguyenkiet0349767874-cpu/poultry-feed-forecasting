# DÀN Ý & KỊCH BẢN THUYẾT TRÌNH BẢO VỆ ĐỒ ÁN CƠ SỞ 2 (G5.2)

- **Đề tài:** Xây dựng hệ thống dự báo lượng thức ăn tiêu thụ trong trang trại gà
- **Sinh viên thực hiện:** Nguyễn Tuấn Kiệt — **MSSV:** 234795
- **Tệp trình chiếu:** `docs/Slide_Bao_Ve_Do_An_Co_So_2.pptx` (`15` slide, tỷ lệ `16:9`)
- **Tổng thời lượng dự kiến:** ~`11 phút 30 giây` (phù hợp khung bảo vệ `10–12 phút`, chưa tính Q&A)
- **Nguồn số liệu:** Trích xuất tự động 100% từ `reports/` và `models/model_metadata.json`

---

## TỔNG QUAN PHÂN BỔ THỜI LƯỢNG 15 SLIDE

| Slide | Tiêu đề | Thời lượng | Trực quan chính |
| :---: | :--- | :---: | :--- |
| **01** | Trang bìa — Giới thiệu Đề tài | 0:40 | Trang bìa Navy + 4 chỉ số nổi bật |
| **02** | Đặt vấn đề và Mục tiêu nghiên cứu | 0:50 | 2 cột: Thách thức thực tiễn & 4 thẻ Mục tiêu |
| **03** | Tổng quan tập dữ liệu và Phân tích khám phá (EDA) | 0:45 | 3 thẻ thống kê + 4 ý EDA + 01_eda_feed_by_age.png |
| **04** | Quy trình làm sạch 2 tầng & Nội suy cô lập (G2.2) | 0:45 | Pipeline 4 bước + 02_cleaning_before_after.png |
| **05** | Trích xuất 10 đặc trưng mới & Chia tập chống Data Leakage | 0:55 | 3 thẻ nhóm đặc trưng + Thanh thời gian 60/20/20 |
| **06** | Kiến trúc hệ thống OOP & Nhất quán Train–Serving | 0:50 | Sơ đồ kiến trúc 03_system_architecture.png + 3 điểm nhấn |
| **07** | Hiệu quả của Feature Engineering qua Baseline (G2.3) | 0:45 | Bảng G2.3 + Callout -70,5% + 03_baseline_performance.png |
| **08** | So sánh đa mô hình (G3.1) & Tối ưu Optuna (G3.2) | 0:55 | Bảng Trước/Sau G3.2 + 3 lý do chọn RF + 05_g3_2_tuning_comparison.png |
| **09** | Đánh giá chính thức trên tập Test độc lập (G4.1) | 0:55 | 4 KPI lớn + Bảng 5 mô hình + 06_test_actual_vs_predicted.png |
| **10** | Hiệu năng theo 5 lứa Test & 4 giai đoạn sinh trưởng | 0:45 | Bảng 4 giai đoạn + 06_test_batch_trajectories.png |
| **11** | Giải thích mô hình bằng giá trị SHAP (G4.2) | 0:50 | Callout 91,92% + 4 ý XAI + 07_shap_summary_importance.png |
| **12** | Phân tích lỗi dự báo & Phát hiện khoa học | 0:50 | 3 thẻ nguyên nhân + Box phát hiện + 07_error_analysis_breakdown.png |
| **13** | Phần mềm Desktop & Web Streamlit 5 Tab — Kiểm thử 100% | 1:00 | 3 thẻ tổng hợp 5 Tab + Thẻ 46/46 pytest + Hộp Desktop & Video |
| **14** | Kết luận, Hạn chế và Hướng phát triển | 0:55 | 3 cột cân đối: Kết quả • Hạn chế • Hướng phát triển |
| **15** | Cảm ơn Hội đồng & Sẵn sàng trả lời câu hỏi (Q&A) | 0:30 | Trang kết thúc Navy + 5 câu Q&A dự phòng trong Notes |

---

## CHI TIẾT LỜI THOẠI THUYẾT TRÌNH TỪNG SLIDE

### Slide 01: Trang bìa — Giới thiệu Đề tài *(Dự kiến: 0:40)*
- **Bố cục / Hình ảnh:** Trang bìa Navy + 4 chỉ số nổi bật
- **Lời thoại thuyết trình (đã nhúng sẵn vào Presenter Notes trong `.pptx`):**

Kính chào Quý Thầy Cô trong Hội đồng chấm Đồ án Cơ sở 2. Em tên là Nguyễn Tuấn Kiệt, MSSV 234795. Hôm nay em xin phép trình bày kết quả đồ án với đề tài: 'Xây dựng hệ thống dự báo lượng thức ăn tiêu thụ trong trang trại gà'. Đề tài triển khai trọn vẹn một quy trình Khoa học Dữ liệu khép kín chống rò rỉ dữ liệu, đạt sai số tương đối 3,30% và R² bằng 0,9942 trên tập Test độc lập, đồng thời đóng gói thành phần mềm Desktop Windows 1-Click & ứng dụng Web Streamlit 5 Tab với 46/46 bài kiểm thử tự động đạt 100%. Bài trình bày của em kéo dài khoảng 10 đến 12 phút.

---

### Slide 02: Đặt vấn đề và Mục tiêu nghiên cứu *(Dự kiến: 0:50)*
- **Bố cục / Hình ảnh:** 2 cột: Thách thức thực tiễn & 4 thẻ Mục tiêu
- **Lời thoại thuyết trình (đã nhúng sẵn vào Presenter Notes trong `.pptx`):**

Trong chăn nuôi gà thịt công nghiệp, thức ăn chiếm tới 60 đến 70% tổng chi phí sản xuất. Nếu trang trại dự báo thiếu cám sẽ làm chậm tăng trọng và tăng hệ số FCR; ngược lại nhập dư gây đọng vốn và nguy cơ ẩm mốc trong khí hậu nóng ẩm. Đặc biệt, gà cao sản như Ross 308 và Cobb 500 rất nhạy cảm với stress nhiệt THI — khi trời nóng gà giảm ăn từ 5 đến 20%, điều mà các bảng tra định mức tĩnh không nắm bắt được. Vì vậy, đồ án hướng tới 4 mục tiêu: xây dựng pipeline khoa học dữ liệu khép kín không rò rỉ; huấn luyện và tối ưu mô hình bằng Optuna kết hợp GroupKFold; giải thích minh bạch bằng SHAP cùng phân tích lỗi; và đóng gói thành Phần mềm Desktop Windows 1-Click cùng Web Streamlit 5 Tab đạt 46/46 kiểm thử tự động.

---

### Slide 03: Tổng quan tập dữ liệu và Phân tích khám phá (EDA) *(Dự kiến: 0:45)*
- **Bố cục / Hình ảnh:** 3 thẻ thống kê + 4 ý EDA + 01_eda_feed_by_age.png
- **Lời thoại thuyết trình (đã nhúng sẵn vào Presenter Notes trong `.pptx`):**

Tập dữ liệu nghiên cứu gồm 1.125 bản ghi tương ứng 25 lứa nuôi trọn vẹn, mỗi lứa 45 ngày tuổi từ tháng 01/2024 đến tháng 02/2025 trên 5 chuồng nuôi, cân bằng giữa hai giống gà thịt công nghiệp là Ross 308 (13 lứa) và Cobb 500 (12 lứa). Quan sát biểu đồ bên phải cho thấy lượng thức ăn tăng mạnh phi tuyến theo đường cong chữ S Gompertz, từ khoảng 135 kg mỗi chuồng ở ngày đầu tiên lên tới trên 2.200 kg ở giai đoạn xuất chuồng ngày 45; đồng thời xuất hiện các điểm gai bất thường và khoảng trống dữ liệu cảm biến chiếm 2,49% mô phỏng sát thực tế vận hành trang trại.

---

### Slide 04: Quy trình làm sạch 2 tầng & Nội suy cô lập (G2.2) *(Dự kiến: 0:45)*
- **Bố cục / Hình ảnh:** Pipeline 4 bước + 02_cleaning_before_after.png
- **Lời thoại thuyết trình (đã nhúng sẵn vào Presenter Notes trong `.pptx`):**

Từ các phát hiện ở bước EDA, em xây dựng quy trình làm sạch hai tầng trong lớp FeedDataProcessor. Tầng 1 loại bỏ các giá trị vượt ngưỡng vật lý – sinh học như nhiệt độ ngoài khoảng 10 đến 45 độ C hay lượng ăn âm. Tầng 2 áp dụng ngưỡng 3 lần IQR theo từng tuần tuổi để không xóa nhầm mức tiêu thụ lớn tự nhiên ở tuần 6 và tuần 7. Toàn bộ 11 ngoại lai phát hiện cùng 112 giá trị khuyết thiếu ban đầu được nội suy tuyến tính cô lập hoàn toàn trong từng mã lứa batch_id — bảo toàn trọn vẹn 1.125 dòng chuỗi ngày với 0% missing và tuyệt đối không nội suy chéo sang lứa khác. Biểu đồ bên phải cho thấy các điểm ngoại lai gai nhọn ở trọng lượng, nhiệt độ, độ ẩm và thức ăn đã được đưa về đúng phân bố chuẩn sinh học.

---

### Slide 05: Trích xuất 10 đặc trưng mới & Chia tập chống Data Leakage *(Dự kiến: 0:55)*
- **Bố cục / Hình ảnh:** 3 thẻ nhóm đặc trưng + Thanh thời gian 60/20/20
- **Lời thoại thuyết trình (đã nhúng sẵn vào Presenter Notes trong `.pptx`):**

Bước trích xuất đặc trưng là đòn bẩy quan trọng nhất của đồ án. Từ 9 cột thô ban đầu, em tạo thêm 10 đặc trưng chia làm 3 nhóm: nhóm môi trường gồm chỉ số stress nhiệt THI và độ lệch nhiệt độ so với nhiệt độ úm chuẩn theo tuần tuổi; nhóm sinh học gồm tổng sinh khối toàn đàn total_biomass_kg đạt tương quan dương 0,952 và mã hóa tuần hoàn sin/cos theo tháng; nhóm chuỗi thời gian nhân quả gồm feed_lag_1, trung bình trượt 3 ngày quá khứ và tăng trọng 1 ngày — toàn bộ đều cô lập theo từng lứa và gán tường minh 0,0 ở ngày 1, tuyệt đối không dùng bfill để tránh lộ dữ liệu tương lai. Về chia tập, thay vì trộn ngẫu nhiên theo dòng gây rò rỉ thời gian, em chia cố định theo trọn vẹn lứa nuôi: 15 lứa đầu làm Train (675 dòng), 5 lứa giữa làm Validation (225 dòng), và 5 lứa mùa đông cuối cùng giữ khóa kín làm tập Test.

---

### Slide 06: Kiến trúc hệ thống OOP & Nhất quán Train–Serving *(Dự kiến: 0:50)*
- **Bố cục / Hình ảnh:** Sơ đồ kiến trúc 03_system_architecture.png + 3 điểm nhấn
- **Lời thoại thuyết trình (đã nhúng sẵn vào Presenter Notes trong `.pptx`):**

Slide này trình bày tổng thể kiến trúc phần mềm hướng đối tượng của hệ thống. Phía trên là luồng huấn luyện và đánh giá ngoại tuyến đi qua 4 lớp chuyên biệt: PoultryDataGenerator, FeedDataProcessor, ModelTrainer và RegressionEvaluator, tất cả dùng chung một cấu hình duy nhất trong ProjectConfig. Điểm nhấn kỹ thuật nằm ở luồng suy luận phía dưới: để giải quyết triệt để rủi ro sai lệch đặc trưng giữa lúc huấn luyện và lúc chạy thực tế (Train-Serving Skew), tệp best_feed_model.joblib lưu trọn bộ sklearn Pipeline bao gồm cả ColumnTransformer, đồng thời lớp FeedPredictor tái sử dụng trực tiếp hàm engineer_features() của FeedDataProcessor để sinh chính xác 19 đặc trưng phục vụ cho ứng dụng Web Streamlit 5 Tab và phần mềm Desktop Windows.

---

### Slide 07: Hiệu quả của Feature Engineering qua Baseline (G2.3) *(Dự kiến: 0:45)*
- **Bố cục / Hình ảnh:** Bảng G2.3 + Callout -70,5% + 03_baseline_performance.png
- **Lời thoại thuyết trình (đã nhúng sẵn vào Presenter Notes trong `.pptx`):**

Để đo lường định lượng tác động của 10 đặc trưng mới, em thực nghiệm mốc Baseline Trước và Sau Feature Engineering trên tập Validation. Trước khi tạo đặc trưng, cả Linear và Ridge đều đạt Val RMSE rất cao tới 157,21 kg — kém xa cả mô hình ngây thơ lấy giá trị ngày hôm qua (72 kg) — do hồi quy tuyến tính không tự biểu diễn được tích giữa quy mô đàn và trọng lượng. Sau khi bổ sung 10 đặc trưng mới, Ridge Regression giảm Val RMSE từ 157,21 xuống chỉ còn 46,38 kg, tức giảm 70,5% sai số, và vượt mốc Naive tới 35,6%. Tuy nhiên, nhược điểm lớn của hồi quy tuyến tính là vẫn phát sinh dự báo âm -9,65 kg ở ngày đầu tiên, đặt ra yêu cầu chuyển sang các mô hình cây phi tuyến.

---

### Slide 08: So sánh đa mô hình (G3.1) & Tối ưu Optuna (G3.2) *(Dự kiến: 0:55)*
- **Bố cục / Hình ảnh:** Bảng Trước/Sau G3.2 + 3 lý do chọn RF + 05_g3_2_tuning_comparison.png
- **Lời thoại thuyết trình (đã nhúng sẵn vào Presenter Notes trong `.pptx`):**

Ở G3.1, khi so sánh 5 thuật toán ở tham số mặc định, các mô hình Boosting và Forest có dấu hiệu quá khớp rõ rệt trên 675 dòng Train — ví dụ XGBoost có Overfit Gap tới 50,7 kg. Sang G3.2, em chạy tối ưu Optuna với 185 trials kết hợp kiểm định chéo 5-Fold GroupKFold nhóm theo mã lứa chỉ trên tập Train. Cả 4 mô hình đều giảm rõ rệt CV RMSE. Tuy nhiên, khi đánh giá trên tập Validation rơi vào mùa thu ẩm (độ ẩm trung bình tăng từ 66% lên 73%), chỉ có Random Forest tối ưu cải thiện đồng bộ mọi chỉ số: giảm Val RMSE từ 57,60 xuống 53,09 kg, thu hẹp Overfit Gap tới 30,7%, đạt Val MAPE thấp nhất 3,46% và 100% dự báo luôn dương. Do đó, em đóng băng Random Forest tối ưu làm mô hình chính thức.

---

### Slide 09: Đánh giá chính thức trên tập Test độc lập (G4.1) *(Dự kiến: 0:55)*
- **Bố cục / Hình ảnh:** 4 KPI lớn + Bảng 5 mô hình + 06_test_actual_vs_predicted.png
- **Lời thoại thuyết trình (đã nhúng sẵn vào Presenter Notes trong `.pptx`):**

Sau khi đóng băng mô hình, em mở khóa tập Test độc lập gồm 5 lứa cuối cùng BATCH_021 đến BATCH_025 với 225 bản ghi giai đoạn mùa đông và chỉ đánh giá đúng một lần duy nhất. Kết quả khẳng định năng lực tổng quát hóa vượt trội của Random Forest tối ưu: Test RMSE đạt 49,44 kg (còn tốt hơn cả Validation 53,09 kg), Test MAE bằng 36,02 kg, Test MAPE đạt 3,30% — thấp nhất toàn bộ 5 mô hình đối chiếu — cùng hệ số R² đạt 0,9942 và tuyệt đối không có dự báo âm nào. Trong khi đó, dù Ridge Baseline có RMSE xấp xỉ 48,30 kg, nhưng sai số tương đối MAPE lên tới 6,33% và tiếp tục dự báo âm -27,82 kg.

---

### Slide 10: Hiệu năng theo 5 lứa Test & 4 giai đoạn sinh trưởng *(Dự kiến: 0:45)*
- **Bố cục / Hình ảnh:** Bảng 4 giai đoạn + 06_test_batch_trajectories.png
- **Lời thoại thuyết trình (đã nhúng sẵn vào Presenter Notes trong `.pptx`):**

Phân rã chi tiết trên 5 lứa Test và 4 giai đoạn sinh trưởng cho thấy mô hình bám sát đường cong thực tế suốt cả 45 ngày nuôi. Giai đoạn tăng trưởng mạnh từ Tuần 2 đến Tuần 5 đạt sai số tương đối rất thấp chỉ 2,70 đến 2,86%, còn hiệu năng giữa hai giống Ross 308 (3,44%) và Cobb 500 (3,10%) rất đồng đều. Quan sát biểu đồ quỹ đạo bên phải, 4 lứa từ BATCH_022 đến BATCH_025 khớp gần như trùng khít — tốt nhất là BATCH_023 với MAPE 2,39%. Riêng lứa đầu tiên BATCH_021 có đường dự báo hơi cao hơn thực tế (MAPE 5,14%), và chúng ta sẽ giải mã chính xác nguyên nhân bằng phân tích lỗi ở Slide 12.

---

### Slide 11: Giải thích mô hình bằng giá trị SHAP (G4.2) *(Dự kiến: 0:50)*
- **Bố cục / Hình ảnh:** Callout 91,92% + 4 ý XAI + 07_shap_summary_importance.png
- **Lời thoại thuyết trình (đã nhúng sẵn vào Presenter Notes trong `.pptx`):**

Để đảm bảo mô hình không hoạt động như một hộp đen, em tách lớp RandomForest bên trong Pipeline và chạy shap.TreeExplainer kết hợp Permutation Importance trên toàn bộ 225 mẫu Test. Kết quả rất thuyết phục: chỉ riêng 4 đặc trưng mới tạo ở bước Feature Engineering đã đóng góp tới 91,92% tổng sức mạnh dự báo — đứng đầu là feed_lag_1 (40,80%), feed_rolling_mean_3d (36,15%), total_biomass_kg (11,66%) và weight_gain_1d (3,31%). Đặc biệt, khi phân tích biểu đồ SHAP Dependence cho yếu tố thời tiết, ngay khi chỉ số THI vượt ngưỡng 78, giá trị SHAP chuyển mạnh sang miền âm với độ dốc âm 0,53 kg mỗi độ C độ lệch nhiệt — chứng minh mô hình đã học đúng quy luật sinh lý giảm ăn khi stress nhiệt của gia cầm.

---

### Slide 12: Phân tích lỗi dự báo & Phát hiện khoa học *(Dự kiến: 0:50)*
- **Bố cục / Hình ảnh:** 3 thẻ nguyên nhân + Box phát hiện + 07_error_analysis_breakdown.png
- **Lời thoại thuyết trình (đã nhúng sẵn vào Presenter Notes trong `.pptx`):**

Phân tích sâu Top 10 sai số lớn nhất và phân rã toàn bộ 225 mẫu Test thành 5 nhóm nguyên nhân đã mang lại ba phát hiện kỹ thuật rất giá trị. Thứ nhất, lý do BATCH_021 bị lệch dương trung bình +39,38 kg là vì đàn chỉ khoảng 7.865 con — nhỏ hơn mức tối thiểu 8.781 con trong tập Train. Do Random Forest dự báo bằng trung bình tại nút lá nên bị hiệu ứng chặn sàn khi ngoại suy ngoài miền quy mô đàn. Thứ hai, tại ngày tuổi thứ 1, việc khởi tạo lag bằng 0 để chống rò rỉ dữ liệu khiến MAPE ngày đầu ở mức 7,96%. Thứ ba, ở Tuần 6–7 khi tổng cám vượt 2,5 tấn/ngày, sai số tuyệt đối lên 81,22 kg nhưng sai số tương đối vẫn rất tốt ở 3,46%. Phát hiện này dẫn thẳng tới giải pháp nâng cấp rõ ràng: chuẩn hóa biến mục tiêu sang g/con/ngày rồi nhân ngược với quy mô đàn.

---

### Slide 13: Phần mềm Desktop & Web Streamlit 5 Tab — Kiểm thử 100% *(Dự kiến: 1:00)*
- **Bố cục / Hình ảnh:** 3 thẻ tổng hợp 5 Tab + Thẻ 46/46 pytest + Hộp Desktop & Video
- **Lời thoại thuyết trình (đã nhúng sẵn vào Presenter Notes trong `.pptx`):**

Để đưa mô hình đến tay người vận hành trang trại, em đã phát triển ứng dụng Web Demo bằng Streamlit gồm 5 Tab nghiệp vụ và đóng gói thành Phần mềm Desktop Windows 1-Click qua run_desktop_app.bat (tự động mở cửa sổ riêng trên Edge/Chrome, ẩn cửa sổ dòng lệnh và có shortcut ngoài Desktop). Tab 1 hỗ trợ dự báo đơn lẻ theo ngày với 3 kịch bản mẫu, cảnh báo stress nhiệt 4 cấp và lưu nhật ký SQLite. Tab 2 điều phối đồng thời cả 5 chuồng BARN_A đến BARN_E. Tab 3 cho phép tải lên tệp CSV cả lứa 45 ngày (55,47 tấn cám), dự báo đệ quy khi thiếu lag và tự động chấm điểm khi có nhãn thực tế. Tab 4 tích hợp 6 công cụ quản lý kho bao cám, dự báo 7 ngày và tồn kho Silo, giám sát FCR, phân tích kinh tế lợi nhuận, mô phỏng What-If 2D và Đấu trường AI. Tab 5 đồng bộ trực tiếp KPI tập Test độc lập, bảng SHAP, Top 10 lỗi và 16 biểu đồ 300 dpi từ reports/. Toàn bộ hệ thống vượt qua 46/46 bài kiểm thử tự động pytest (gồm 10 kịch bản biên), kiểm thử tương tác Streamlit AppTest đủ 5 Tab và trình khởi chạy Desktop App với 0 lỗi. [Gợi ý cho người trình bày: Tại đây có thể nhấp đúp run_desktop_app.bat để demo trực tiếp hoặc phát Video Demo Full HD trong docs/Demo_HeThong_DuBaoThucAnGa.mp4.]

---

### Slide 14: Kết luận, Hạn chế và Hướng phát triển *(Dự kiến: 0:55)*
- **Bố cục / Hình ảnh:** 3 cột cân đối: Kết quả • Hạn chế • Hướng phát triển
- **Lời thoại thuyết trình (đã nhúng sẵn vào Presenter Notes trong `.pptx`):**

Tóm lại, đồ án đã hoàn thành trọn vẹn 4 mục tiêu đề ra: xây dựng pipeline học máy hướng đối tượng chống rò rỉ dữ liệu, đạt Test MAPE 3,30% và R² 0,9942 với 0 dự báo âm, chứng minh tính minh bạch sinh học bằng SHAP, và đóng gói thành công Phần mềm Desktop Windows 1-Click cùng Web Streamlit 5 Tab với 46 bài kiểm thử đạt 100%. Em cũng nhìn nhận thẳng thắn các hạn chế như dữ liệu mô phỏng chưa có sự cố dịch bệnh thực địa, hiện tượng chặn sàn ngoại suy ở đàn nhỏ và khởi động lạnh ngày 1. Trong tương lai, 4 nâng cấp trọng tâm là: chuẩn hóa biến mục tiêu sang g/con/ngày, kết nối cảm biến IoT thực địa qua MQTT và cảnh báo Zalo/Telegram, mở rộng dự báo đa bước 3–7 ngày bằng LSTM/TFT, và đóng gói triển khai chuẩn MLOps với Docker và FastAPI.

---

### Slide 15: Cảm ơn Hội đồng & Sẵn sàng trả lời câu hỏi (Q&A) *(Dự kiến: 0:30)*
- **Bố cục / Hình ảnh:** Trang kết thúc Navy + 5 câu Q&A dự phòng trong Notes
- **Lời thoại thuyết trình (đã nhúng sẵn vào Presenter Notes trong `.pptx`):**

Phần trình bày Đồ án Cơ sở 2 của em đến đây là kết thúc. Em xin chân thành cảm ơn Quý Thầy Cô trong Hội đồng đã lắng nghe. Em rất mong nhận được ý kiến đóng góp và sẵn sàng giải đáp các câu hỏi cũng như chạy Demo trực tiếp ứng dụng ạ.

--- GỢI Ý TRẢ LỜI NHANH 5 CÂU HỎI PHẢN BIỆN THƯỜNG GẶP ---
1. Tại sao không chọn Ridge dù Test RMSE 48,30 kg thấp hơn 49,44 kg của Random Forest?
   → Ridge có Test MAPE 6,33% (cao gần gấp đôi 3,30% của RF) và dự báo âm phi lý (-27,82 kg ở ngày 1). Trong vận hành trại gà, dự báo âm và sai số lớn ở giai đoạn gà con là không chấp nhận được.
2. Làm sao đảm bảo chắc chắn không bị Data Leakage?
   → 4 lớp phòng vệ: nội suy cô lập từng batch_id; biến lag ngày 1 gán 0,0 (không dùng bfill); chia cố định theo trình tự thời gian lứa nuôi (15/5/5); ColumnTransformer chỉ fit trên Train và có unit test tự động kiểm chứng.
3. Tại sao XGBoost/LightGBM tối ưu CV tốt nhưng kém hơn RF trên tập Validation?
   → Do dịch chuyển phân phối mùa vụ (Train tháng 1–9 độ ẩm 66%, Validation thu ẩm độ ẩm 73%); Boosting dễ quá khớp cấu trúc chuỗi mùa trước hơn cơ chế Bagging có điều chuẩn của Random Forest.
4. Tại sao BATCH_021 có sai số lệch dương +39 kg và cách xử lý?
   → Do đàn BATCH_021 nhỏ (~7.865 con) nằm ngoài biên nhỏ nhất tập Train (8.781 con), nên nút lá RF bị chặn sàn. Cách giải triệt để là dự báo biến mục tiêu chuẩn hóa g/con/ngày rồi nhân ngược với flock_size.
5. Nếu triển khai ngoài trang trại thực cần thay đổi gì?
   → Giữ nguyên kiến trúc OOP & pipeline; thay nguồn CSV mô phỏng bằng dữ liệu thực từ cảm biến nhiệt–ẩm MQTT và cân silo load-cell, hiệu chỉnh lại mô hình theo dữ liệu thực và bổ sung đặc trưng vắc-xin/giai đoạn cám.

---
