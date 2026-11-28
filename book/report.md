# Báo cáo so sánh và kết luận

Sau khi chạy các thí nghiệm, tổng hợp phương pháp điền khuyết theo RMSE từng biến, lựa chọn đặc trưng theo F1 và các bước xử lý văn bản ảnh hưởng lớn nhất đến phân loại cảm xúc. Dẫn lại bảng kết quả ở chương tương ứng.

## WeatherAUS

Các thí nghiệm tách mục tiêu tái tạo phép đo thiếu khỏi mục tiêu dự báo mưa. Chương 04 đối chiếu tác động của điền khuyết, mã hóa, scaling và tái cân bằng trên cùng năm kỳ phát triển. [Ablation và pipeline](weather/04_ablation_pipeline.ipynb)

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

Chương 2 dùng cùng dữ liệu đã điền trung vị để so sánh năm đầu ra scaling. Ba phép affine giữ hình dạng phân phối từng biến. Quantile thay đổi hình dạng phân phối và khoảng cách giữa các giá trị cực đoan. Chương 4 kiểm tra riêng tác động của điền khuyết lên dự báo. Khi giữ nguyên ordinal encoding và Standard Scaling, thay trung vị bằng k-NN (k = 10) làm macro F1 trung bình tăng từ 0,73776 lên 0,74467. k-NN đạt điểm cao hơn ở 4/5 fold theo thời gian. [So sánh scaling ở Chương 2](weather/02_imputation_outliers_scaling.ipynb) · [Thí nghiệm E1 ở Chương 4](weather/04_ablation_pipeline.ipynb)

### Mã hóa, chọn biến và giảm chiều

VIF cực đại nằm trong khoảng 32–34 trên fold đại diện. Chương 03 so sánh số chiều có VIF vượt 5 và 10, tách nhóm khí tượng khỏi cột đầu ra của encoder. Tương quan cao giữa nhiều phép đo khí tượng vẫn tồn tại sau mã hóa. Biểu diễn ordinal một cột mỗi thuộc tính giúp đánh giá bộ chọn theo số biến gốc.

Trên mẫu 20.000 dòng, bộ lọc ANOVA/χ² với 5 biến đạt macro F1 trung bình 0,701, Gradient Boosting với 5 biến đạt 0,725. Khi giữ toàn bộ 21 biến, điểm trung bình là 0,738. RFECV chọn lần lượt 20, 10, 21, 21 và 21 biến theo năm fold ngoài, macro F1 trung bình 0,73754. Xếp hạng ANOVA/χ² bằng log xác suất đuôi tách được bốn biến có p hiển thị bằng 0 ở fold cuối, theo thứ tự Humidity3pm, Sunshine, RainToday và Cloud3pm. Dùng cả 21 biến cho mô hình cuối. Các biểu đồ PCA, t-SNE và UMAP dùng cùng 5.000 dòng, trên biểu diễn one-hot. Hai chiều có thể làm mất thông tin hữu ích cho dự báo. Đánh giá phân loại vì thế dựa vào fold theo thời gian. [Bảng thứ hạng, đường F1 và hình chiếu](weather/03_feature_engineering_evaluation.ipynb) {cite:p}`umap2018`

Hai trục PCA đầu giải thích 41,95% phương sai. Cần 57 thành phần để giữ 95%. Trong hình chiếu hai chiều, tỷ lệ láng giềng khác lớp trong 10 điểm gần nhất lần lượt là 24,7% (PCA), 24,2% (t-SNE) và 25,8% (UMAP). Mức chồng lấp còn đáng kể trên cả ba hình.

### Ablation và so sánh encoder qua năm fold

Đối chứng dùng trung vị, ordinal, Z-score cho biến số, đủ 21 thuộc tính và phân phối lớp gốc. Logistic Regression, tập dòng đánh giá, seed và lịch chia được cố định. Giữ đơn vị đầu ra của biến phân loại trong mọi cấu hình. Chênh lệch giữa encoder vì thế bao gồm ảnh hưởng của đơn vị mã lên regularization. k-NN dùng Z-score riêng cho khoảng cách và tối đa 6.000 hàng tham chiếu train, sau đó trả về đơn vị gốc trước scaling dự báo.

| Cấu hình | Macro F1 trung bình | SD | Chênh với baseline | Số fold cao hơn | Thời gian trung bình (s) |
|---|---:|---:|---:|---:|---:|
| Baseline | 0,73776 | 0,02211 | 0 | 0/5 | 0,09 |
| E1 k-NN | 0,74467 | 0,01803 | +0,00690 | 4/5 | 5,39 |
| E2 Trung bình | 0,73722 | 0,02016 | −0,00054 | 3/5 | 0,08 |
| E3 One-hot | 0,74362 | 0,02231 | +0,00586 | 3/5 | 0,10 |
| E4 Robust | 0,73770 | 0,02227 | −0,00006 | 1/5 | 0,10 |
| E5 Min-Max | 0,72901 | 0,02155 | −0,00875 | 0/5 | 0,10 |
| E6 Quantile uniform | 0,72827 | 0,02216 | −0,00949 | 0/5 | 0,12 |
| E7 Quantile normal | 0,73592 | 0,01674 | −0,00184 | 2/5 | 0,14 |
| E8 k-NN + one-hot | 0,75115 | 0,01466 | +0,01339 | 4/5 | 4,95 |

E1–E7 thay một thành phần, E8 thử phối hợp. Trên biểu diễn ordinal, đổi trung vị sang k-NN cải thiện F1 dù điền trung bình tốt hơn riêng Rainfall trong thí nghiệm tái tạo. RMSE theo từng ô và khả năng dự báo nhãn đo hai mục tiêu khác nhau. Standard và Robust gần nhau, còn Min-Max và hai Quantile có F1 trung bình thấp hơn. Đối chứng chỉ dùng trường 9am/3pm và địa điểm đạt 0,71886 macro F1 so với 0,73776 của đối chứng đủ biến. Chênh lệch này không tách được đóng góp riêng của từng phép đo ngày.

| Encoder | Macro F1 trung bình ± SD | AUC trung bình | Số chiều trung bình |
|---|---:|---:|---:|
| Ordinal | 0,73776 ± 0,02211 | 0,86342 | 21 |
| One-hot | 0,74362 ± 0,02231 | 0,86998 | 112,2 |
| Binary | 0,73926 ± 0,02006 | 0,86800 | 39 |
| Frequency | 0,73721 ± 0,02026 | 0,86802 | 21 |
| Target | 0,73859 ± 0,01968 | 0,86723 | 21 |

One-hot thắng ordinal ở 3/5 fold. Binary và target chỉ tăng khoảng 0,0015 và 0,0008 macro F1, dưới ngưỡng lựa chọn 0,002. Trên fold VIF đại diện, one-hot có 8 cột vượt 10, gồm 6 cột khí tượng và 2 cột mã hóa. Các encoder còn lại có 5 cột khí tượng vượt 10 và không có cột mã hóa vượt 10. Số chiều lớn hơn là chi phí của một biểu diễn linh hoạt hơn cho biến danh nghĩa. [VIF](weather/03_feature_engineering_evaluation.ipynb) · [Chỉ số từng fold, thời gian và đồ thị](weather/04_ablation_pipeline.ipynb)

### Cấu hình khóa và kỳ holdout lịch sử

Quy tắc đặt trước yêu cầu tăng ít nhất 0,002 macro F1 và thắng ít nhất 3/5 fold. Khi nhiều cấu hình nằm trong 0,002 so với phương án tốt nhất, ưu tiên cấu hình đơn giản theo thứ tự trong notebook. E8 có mức tăng 0,01339, thắng 4/5 fold và có SD thấp hơn baseline. Chi phí trung bình khoảng 4,95 giây mỗi fold, so với 0,09 giây. Mức chi phí này phù hợp với thí nghiệm offline, nhưng cần đo lại nếu dùng để dự báo nhiều yêu cầu.

Khóa **k-NN k=10, one-hot, Standard Scaling cho biến số, đủ 21 thuộc tính gốc và không resampling**. Kết quả RFE trên ordinal vẫn thuộc giao thức 21 cột, chưa cho phép suy ra bộ con của 114 cột one-hot ở lần refit. Trên E8, under-sampling tăng recall CV từ 0,513 lên 0,776, giảm precision từ 0,720 xuống 0,534 và giảm macro F1 từ 0,75115 xuống 0,74595. SMOTE và ADASYN cho cùng xu hướng đánh đổi. Nội suy có thể tạo tổ hợp dummy không đại diện một trạm thật, nên hai phương pháp này là đối chứng thực nghiệm.

| Cấu hình | Số chiều | Precision ngày mưa | Recall ngày mưa | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline | 21 | 0,72161 | 0,45440 | 0,72965 | 0,85105 |
| E8 đã khóa | 114 | 0,70824 | 0,53221 | 0,75622 | 0,86680 |

Hai hàng dùng cùng 28.445 quan sát holdout và ngưỡng mặc định. Refit trên 113.701 dòng phát triển mất khoảng 57,82 giây với E8, so với 1,27 giây cho baseline. Phần tham chiếu k-NN giới hạn 6.000 hàng, còn classifier fit toàn bộ train đã biến đổi. Vì các fold thời gian có train chồng lấp và holdout từng được xem, các chênh lệch là bằng chứng mô tả trong nghiên cứu này. [Pipeline đã khóa và đánh giá holdout](weather/04_ablation_pipeline.ipynb)

### Phạm vi dự báo và kiểm toán

Trên 142.017 cặp trạm/ngày liên tiếp có nhãn so sánh được, RainTomorrow khớp 100% với RainToday của ngày kế tiếp. Trên 142.199 dòng đủ dữ liệu, RainToday khớp 100% với điều kiện Rainfall > 1 mm. Ghép ngày chỉ phục vụ kiểm chứng ngữ nghĩa nhãn trong EDA. Date phục vụ chia thời gian. RainTomorrow và các cột dựa trên kết quả tương lai như RISK_MM được loại khỏi đầu vào.

BOM công bố các cửa sổ quan trắc khác nhau cho ngày ghi nhận. Nắng và gió giật cực đại thường được tổng hợp đến nửa đêm. Mưa, bốc hơi và nhiệt độ tối thiểu thường được tổng hợp đến 9 giờ; cực đại nhiệt độ được tính trong cửa sổ 24 giờ bắt đầu lúc 9 giờ. CSV thiếu thời điểm phát hành và metadata chi tiết theo trạm, nên sử dụng đủ thuộc tính chỉ đo hiệu năng hồi cứu với hồ sơ đã tổng hợp. Đối chứng 15 giờ giữ địa điểm và các trường 9am/3pm để đo độ nhạy theo tập thuộc tính. [Ghi chú quan trắc BOM](https://www.bom.gov.au/climate/dwo/IDCJDW0000.shtml)

Các mô hình chọn bằng CV chỉ fit biến đổi trên train của từng fold. Target encoding dùng nhãn những block trước đã qua khoảng trống một ngày, với prior 0,5 cho block đầu. PCA, t-SNE và UMAP chỉ dùng tập phát triển cho phân tích khám phá. SMOTE, ADASYN và under-sampling chỉ tác động vào ma trận train. Các phép kiểm tra trong Chương 04 đối chiếu khoảng trống, khóa trạm/ngày, số dòng và hành vi encoder khi thay đổi nhãn validation hoặc nhãn ở block tương lai.

Holdout từ 10/11/2015 đã được đánh giá ở các vòng trước, trong đó có lần sửa scaling. Đây là kỳ lịch sử đã quan sát. Điểm của lần chạy này có giá trị đối chiếu và cần dữ liệu thực sự mới để xác nhận khả năng tổng quát độc lập. Nếu dùng để dự báo vận hành, cần kiểm tra thời điểm phát hành mỗi biến và khả năng cửa sổ đo giao với khoảng nhãn mưa. [Kiểm toán và kết quả holdout](weather/04_ablation_pipeline.ipynb)
