# Báo cáo so sánh và kết luận

Sau khi chạy các thí nghiệm, tổng hợp phương pháp điền khuyết theo RMSE từng biến, lựa chọn đặc trưng theo F1 và các bước xử lý văn bản ảnh hưởng lớn nhất đến phân loại cảm xúc. Dẫn lại bảng kết quả ở chương tương ứng.

## WeatherAUS

Trên 28.445 quan sát cuối kỳ, pipeline có random under-sampling phát hiện được 73,2% ngày mưa. Baseline phát hiện 45,5%. Đổi lại, trong những ngày mô hình dự báo mưa, tỷ lệ thực sự có mưa giảm từ 72,2% xuống 52,5%. Đây là tác động thực tiễn lớn nhất của thay đổi tiền xử lý. Hai pipeline có ROC-AUC gần nhau.

### Dữ liệu và thiết kế

Bản WeatherAUS công khai trên Kaggle có 145.460 dòng, 23 cột, 16 thuộc tính số và 49 địa điểm. Dữ liệu trải từ 01/11/2007 đến 25/06/2017. Có 3.267 dòng thiếu nhãn và 0 dòng trùng hoàn toàn. Dữ liệu đáp ứng cả bốn điều kiện chọn bộ dữ liệu. Các phân tích mô tả giữ toàn bộ bảng. Các thí nghiệm có giám sát dùng 113.701 dòng phát triển, bỏ ngày 09/11/2015 ở biên và giữ nguyên toàn bộ test từ 10/11/2015. Khoảng trống một ngày bảo đảm nhãn ngày mai của train có trước thời điểm dự báo đầu tiên của test. [Chương 1](weather/01_eda.ipynb) {cite:p}`weatheraus`

### Phân phối và cơ chế thiếu

Trên tập phát triển, cả 16 biến số đều bác bỏ giả thuyết chuẩn sau hiệu chỉnh Benjamini–Hochberg ở mức 5%. Rainfall có skewness 10,13. Độ lệch có ý nghĩa khi so khoảng cách giữa ngày khô và ngày mưa lớn. MaxTemp và Temp3pm có Pearson 0,985 trên bảng gốc, còn hai phép đo áp suất có Pearson 0,961. Hai cặp này cũng vượt 0,9 theo Spearman.

Sunshine thiếu 48,01% và Evaporation thiếu 43,17%. EM hội tụ sau 32 vòng trên 145.181 dòng có ít nhất một phép đo trong năm biến đã chọn. Thống kê Little bằng 6.953,25 với 73 bậc tự do, p < 0,001. Có 30 mẫu thiếu, mẫu nhỏ nhất chỉ có một dòng. Khác biệt giữa trạm phù hợp với giả thuyết lịch đo hoặc thiết bị ảnh hưởng đến khả năng quan sát. Dữ liệu hiện có chưa đủ để phân biệt MAR và MNAR. [Ma trận thiếu và kiểm định ở chương 1](weather/01_eda.ipynb) {cite:p}`little1988`

### Điền khuyết, ngoại lai và scaling

Trên mẫu phát triển 15.000 dòng, 11.988 dòng được dùng để fit và 3.004 để kiểm tra tái tạo sau khi chừa khoảng trống thời gian. Cùng 4.139 ô có đáp án được che cho mọi phương pháp. NRMSE là trung bình các RMSE theo biến sau khi chia cho độ lệch chuẩn huấn luyện.

| Phương pháp | NRMSE trung bình |
|---|---:|
| k-NN, k = 10 | 0,544 |
| k-NN, k = 5 | 0,598 |
| k-NN, k = 3 | 0,648 |
| MICE có ràng buộc, năm bản điền | 0,683 |
| MICE, năm bản điền | 0,709 |
| Trung bình | 0,968 |
| Trung vị | 0,974 |
| Mode | 1,177 |

MICE gốc sinh 580 lượng mưa âm trên 1.490 lượt điền (298 ô × 5 bản). Sau khi giới hạn miền, cả 10 biến được kiểm tra đều có 0 lượt vượt ngưỡng. RMSE của Rainfall giảm từ 9,92 xuống 8,68 mm; trung bình đơn biến đạt 4,26 mm riêng cho Rainfall. Xét 16 biến với trọng số bằng nhau, NRMSE giảm từ 0,709 xuống 0,683, còn k-NN (k=10) đạt 0,544. Kết luận về bộ điền phụ thuộc vào biến và mục đích sử dụng.

k-NN phù hợp nhất trong thí nghiệm tái tạo này. Mặt nạ MCAR trên các ô đã quan sát chưa mô phỏng được trường hợp một trạm thiếu phép đo suốt nhiều năm. Mode theo trạm khôi phục đúng hướng gió 9 giờ ở 15,9% ô, so với 6,4% bằng mode chung. Do độ chính xác thấp, pipeline phân loại giữ thiếu phân loại thành một mức riêng.

Trên 10.000 dòng, IQR đánh dấu 5.545 dòng, Z-score đánh dấu 588, DBSCAN đánh dấu 189. Các cấu hình IF và LOF có tỷ lệ gắn cờ chịu ảnh hưởng trực tiếp của contamination. Đọc ma trận Jaccard để kiểm tra chúng có đánh dấu cùng dòng hay không. IQR đánh dấu 72,0% ngày mưa, cao hơn 50,7% ngày khô. Do thiếu căn cứ xác định lỗi cảm biến, pipeline giữ các cực trị. Thống kê KS đo dịch chuyển của biên sau loại dòng. Sự chồng lấp giữa hai mẫu hạn chế giá trị suy luận của p-value.

Chương 2 so sánh năm đầu ra scaling trên cùng dữ liệu đã điền trung vị. Ba phép affine giữ hình dạng phân phối từng biến. Quantile thay hình dạng biên và khoảng cách giữa các giá trị cực đoan. Pipeline dùng Z-score và trung vị làm điều kiện chung có chi phí thấp cho các vòng đánh giá; ưu thế tái tạo của k-NN cần được kiểm tra riêng nếu đưa vào dự báo. [Bảng RMSE, KS, Jaccard, Levene và violin plots](weather/02_imputation_outliers_scaling.ipynb)

### Mã hóa, chọn biến và giảm chiều

Trên fold phát triển cuối, one-hot đạt macro F1 0,730 với 114 cột, ordinal đạt 0,713 với 21 cột, binary đạt 0,717 với 39 cột. Frequency và target encoding lần lượt đạt 0,713 và 0,716 với 21 cột. VIF lớn nhất nằm trong khoảng 32–34 dù one-hot đã bỏ mức tham chiếu. Biểu diễn một cột cho mỗi thuộc tính giúp so sánh bộ chọn theo số biến gốc.

Trên mẫu 20.000 dòng, bộ lọc ANOVA/χ² với 5 biến đạt macro F1 trung bình 0,701, Gradient Boosting với 5 biến đạt 0,725. Khi giữ toàn bộ 21 biến, điểm trung bình là 0,738. RFECV chọn lần lượt 20, 10, 21, 21 và 21 biến theo năm fold ngoài, macro F1 trung bình 0,73754. Xếp hạng ANOVA/χ² bằng log xác suất đuôi tách được bốn biến có p hiển thị bằng 0 ở fold cuối, theo thứ tự Humidity3pm, Sunshine, RainToday và Cloud3pm. Dùng cả 21 biến cho mô hình cuối. Các biểu đồ PCA, t-SNE và UMAP dùng cùng 5.000 dòng, trên biểu diễn one-hot. Hai chiều có thể làm mất thông tin hữu ích cho dự báo. Đánh giá phân loại vì thế dựa vào fold theo thời gian. [Bảng thứ hạng, đường F1 và hình chiếu](weather/03_feature_engineering_evaluation.ipynb) {cite:p}`umap2018`

Hai trục PCA đầu giải thích 41,95% phương sai. Cần 57 thành phần để giữ 95%. Trong hình chiếu hai chiều, tỷ lệ láng giềng khác lớp trong 10 điểm gần nhất lần lượt là 24,7% (PCA), 24,2% (t-SNE) và 25,8% (UMAP). Mức chồng lấp còn đáng kể trên cả ba hình.

### Tái cân bằng và kiểm tra cuối

Trong tập phát triển, ngày mưa chiếm 22,45%, tương ứng khoảng 3,45 ngày khô trên một ngày mưa. Giữ nguyên phân phối gốc của các tập đánh giá giúp precision phản ánh tỷ lệ báo động giả ở kỳ dự báo.

Random under-sampling đạt macro F1 trung bình 0,7390 qua năm fold phát triển, so với 0,7384 khi giữ phân phối gốc. Chênh lệch ghép cặp trung bình là +0,000577, với 2/5 fold cao hơn baseline. Fold cuối đóng góp +0,034507; ưu thế macro F1 thay đổi theo giai đoạn. Chốt cấu hình từ tập phát triển. Bảng test là kết quả đánh giá lại trên cùng kỳ đã xem trước khi sửa scaling. Refit trên toàn bộ tập phát triển. Các biến số được điền trung vị và chuẩn hóa, các biến phân loại có mức Missing và mã ordinal. Mọi cột sau mã hóa được chuẩn hóa bằng dữ liệu train trước khi chọn biến, kể cả trong các fold của RFECV. Dùng cùng thang đo cho resampling và Logistic Regression. Cả hai pipeline nhận cùng các dòng test và dùng cùng ngưỡng 0,5.

| Cấu hình trên test | Precision mưa | Recall mưa | F1-macro | ROC-AUC |
|---|---:|---:|---:|---:|
| Baseline, 21 biến | 0,722 | 0,455 | 0,730 | 0,851 |
| SMOTE | 0,524 | 0,731 | 0,734 | 0,852 |
| ADASYN | 0,482 | 0,777 | 0,714 | 0,851 |
| Pipeline đã chọn, under-sampling | 0,525 | 0,732 | 0,735 | 0,852 |

Chênh lệch macro F1 trên test chỉ khoảng 0,005. Mức tăng recall đi kèm nhiều báo động giả hơn và chi phí nghiệp vụ quyết định liệu đánh đổi này có phù hợp. SMOTE và ADASYN nội suy trên mã phân loại nên có thể tạo mã không ứng với trạm hoặc hướng gió có thật. Các phép thử hiện tại chỉ đánh giá giai đoạn sau ở mạng lưới trạm trong dữ liệu. [Phân bố lớp từng fold và đánh giá cuối](weather/03_feature_engineering_evaluation.ipynb)
