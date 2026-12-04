# Báo cáo so sánh và kết luận

## Tóm tắt

WeatherAUS dùng năm fold theo ngày và chọn k-NN kết hợp one-hot, bỏ riêng Rainfall và đạt **0,75457 macro F1** trên CV so với **0,73776** của baseline. IMDb dùng năm fold phân tầng theo nhóm review trùng và chọn TF-IDF 1–2 với Linear SVM, đạt **0,90558** trên CV. Holdout WeatherAUS từng được xem. Test IMDb có 123 dòng nhận diện là trùng với train. Phần kết quả trình bày độ nhạy và phạm vi áp dụng của từng thiết kế.

## Câu hỏi nghiên cứu

1. Các phép đo thiếu và cực trị ảnh hưởng thế nào đến WeatherAUS, và lợi thế điền khuyết có chuyển thành lợi thế dự báo?
2. Mã hóa, scaling và lựa chọn thuộc tính thay đổi kết quả dự báo mưa ra sao khi đánh giá theo ngày?
3. Chuẩn hóa và đơn vị token ảnh hưởng thế nào đến từ vựng, OOV và dự báo sentiment?
4. Biểu diễn từ vựng và ngữ nghĩa khác nhau ra sao về dự báo, độ tách lớp và chi phí?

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

| Phương pháp | Tỷ lệ gắn cờ | Tỷ lệ trong lớp mưa | Tỷ lệ trong lớp khô |
|---|---:|---:|---:|
| IQR | 55,45% | 72,02% | 50,68% |
| Z-score | 5,88% | 11,40% | 4,29% |
| Isolation Forest (0,05) | 5,00% | 10,37% | 3,45% |
| LOF (20 láng giềng) | 5,00% | 7,24% | 4,35% |
| DBSCAN | 1,89% | 4,69% | 1,08% |

Trên 10.000 dòng, IQR đánh dấu 5.545 dòng, Z-score đánh dấu 588, DBSCAN đánh dấu 189. Các cấu hình IF và LOF có tỷ lệ gắn cờ chịu ảnh hưởng trực tiếp của contamination. Đọc ma trận Jaccard để kiểm tra chúng có đánh dấu cùng dòng hay không. IQR đánh dấu 72,0% ngày mưa, cao hơn 50,7% ngày khô. Do thiếu căn cứ xác định lỗi cảm biến, pipeline giữ các cực trị. Thống kê KS đo dịch chuyển của biên sau loại dòng. Sự chồng lấp giữa hai mẫu hạn chế giá trị suy luận của p-value. {cite:p}`liu2008,breunig2000,ester1996`

Chương 2 dùng cùng dữ liệu đã điền trung vị để so sánh năm đầu ra scaling. Ba phép affine giữ hình dạng phân phối từng biến. Quantile thay đổi hình dạng phân phối và khoảng cách giữa các giá trị cực đoan. Chương 4 kiểm tra riêng tác động của điền khuyết lên dự báo. Khi giữ nguyên ordinal encoding và Standard Scaling, thay trung vị bằng k-NN (k = 10) làm macro F1 trung bình tăng từ 0,73776 lên 0,74467. k-NN đạt điểm cao hơn ở 4/5 fold theo thời gian. [So sánh scaling ở Chương 2](weather/02_imputation_outliers_scaling.ipynb) · [Thí nghiệm E1 ở Chương 4](weather/04_ablation_pipeline.ipynb)

### Mã hóa, chọn biến và giảm chiều

VIF cực đại nằm trong khoảng 32–34 trên fold đại diện. Chương 03 so sánh số chiều có VIF vượt 5 và 10, tách nhóm khí tượng khỏi cột đầu ra của encoder. Tương quan cao giữa nhiều phép đo khí tượng vẫn tồn tại sau mã hóa. Biểu diễn ordinal một cột mỗi thuộc tính giúp đánh giá bộ chọn theo số biến gốc.

Trên mẫu 20.000 dòng, bộ lọc ANOVA/χ² với 5 biến đạt macro F1 trung bình 0,701, Gradient Boosting với 5 biến đạt 0,725. Khi giữ toàn bộ 21 biến, điểm trung bình là 0,738. RFECV chọn lần lượt 20, 10, 21, 21 và 21 biến theo năm fold ngoài, macro F1 trung bình 0,73754. Xếp hạng ANOVA/χ² bằng log xác suất đuôi tách được bốn biến có p hiển thị bằng 0 ở fold cuối, theo thứ tự Humidity3pm, Sunshine, RainToday và Cloud3pm. Giữ cả 21 biến ở đối chứng ordinal. Các biểu đồ PCA, t-SNE và UMAP dùng cùng 5.000 dòng, trên biểu diễn one-hot. Hai chiều có thể làm mất thông tin hữu ích cho dự báo. Đánh giá phân loại vì thế dựa vào fold theo thời gian. [Bảng thứ hạng, đường F1 và hình chiếu](weather/03_feature_engineering_evaluation.ipynb) {cite:p}`umap2018`

Hai trục PCA đầu giải thích 41,95% phương sai. Cần 57 thành phần để giữ 95%. Trong hình chiếu hai chiều, tỷ lệ láng giềng khác lớp trong 10 điểm gần nhất lần lượt là 24,7% (PCA), 24,2% (t-SNE) và 26,0% (UMAP tự cài đặt). Mức chồng lấp còn đáng kể trên cả ba hình. Bản UMAP dùng phép hợp mờ trên đồ thị k-NN thưa, rồi tối ưu bố cục bằng lấy mẫu cạnh và lực đẩy với mẫu âm.

### Ablation và so sánh encoder qua năm fold

Đối chứng dùng trung vị, ordinal, Z-score cho biến số, đủ 21 thuộc tính và phân phối lớp gốc. Logistic Regression, tập dòng đánh giá, seed và lịch chia được cố định. Giữ đơn vị đầu ra của biến phân loại trong mọi cấu hình. Chênh lệch giữa encoder vì thế bao gồm ảnh hưởng của đơn vị mã lên regularization. k-NN dùng Z-score riêng cho khoảng cách và tối đa 6.000 hàng tham chiếu train, sau đó trả về đơn vị gốc trước scaling dự báo.

| Cấu hình | Macro F1 trung bình | SD | Chênh với baseline | Số fold cao hơn | Thời gian trung bình (s) |
|---|---:|---:|---:|---:|---:|
| Baseline | 0,73776 | 0,02211 | 0 | 0/5 | 0,10 |
| E1 k-NN | 0,74467 | 0,01803 | +0,00690 | 4/5 | 7,00 |
| E2 Trung bình | 0,73722 | 0,02016 | −0,00054 | 3/5 | 0,14 |
| E3 One-hot | 0,74362 | 0,02231 | +0,00586 | 3/5 | 0,18 |
| E4 Robust | 0,73770 | 0,02227 | −0,00006 | 1/5 | 0,18 |
| E5 Min-Max | 0,72901 | 0,02155 | −0,00875 | 0/5 | 0,18 |
| E6 Quantile uniform | 0,72827 | 0,02216 | −0,00949 | 0/5 | 0,23 |
| E7 Quantile normal | 0,73592 | 0,01674 | −0,00184 | 2/5 | 0,26 |
| E8 k-NN + one-hot | 0,75115 | 0,01466 | +0,01339 | 4/5 | 6,66 |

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

Quy tắc đặt trước yêu cầu tăng ít nhất 0,002 macro F1 và thắng ít nhất 3/5 fold. Khi nhiều cấu hình nằm trong 0,002 so với phương án tốt nhất, ưu tiên cấu hình đơn giản theo thứ tự trong notebook. E8 có mức tăng 0,01339, thắng 4/5 fold và có SD thấp hơn baseline. Chi phí trung bình khoảng 6,66 giây mỗi fold, so với 0,10 giây. Mức chi phí này phù hợp với thí nghiệm offline, nhưng cần đo lại nếu dùng để dự báo nhiều yêu cầu.

Khóa **k-NN k=10, one-hot, Standard Scaling cho biến số, 20 thuộc tính gốc sau khi bỏ Rainfall và không resampling**. Trong 21 phép bỏ riêng thuộc tính, ba phương án vượt ngưỡng 0,002 macro F1 và thắng 4/5 fold. Bỏ Rainfall tăng 0,00342, bỏ WindDir3pm tăng 0,00288, bỏ WindGustDir tăng 0,00226. Chọn bỏ riêng Rainfall theo mức tăng cao nhất, đạt 0,75457 macro F1 trên CV với 20 thuộc tính. Bỏ WindGustSpeed làm giảm mạnh nhất (0,01529). So sánh này đo cả ảnh hưởng lên bước điền k-NN. Ước lượng của phương án thắng có thể lạc quan do chọn trên cùng năm fold. Trên E8 đủ 21 thuộc tính, under-sampling tăng recall CV từ 0,513 lên 0,776, giảm precision từ 0,720 xuống 0,534 và giảm macro F1 từ 0,75115 xuống 0,74595. SMOTE và ADASYN cho cùng xu hướng đánh đổi. Nội suy có thể tạo tổ hợp dummy không đại diện một trạm thật, nên hai phương pháp này là đối chứng thực nghiệm.

| Cấu hình | Số chiều | Precision ngày mưa | Recall ngày mưa | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline | 21 | 0,72161 | 0,45440 | 0,72965 | 0,85105 |
| E8 đủ 21 thuộc tính | 114 | 0,70824 | 0,53221 | 0,75622 | 0,86680 |
| E8 bỏ Rainfall | 113 | 0,70328 | 0,53756 | 0,75679 | 0,86654 |

Cả ba cấu hình dùng cùng 28.445 quan sát holdout và ngưỡng mặc định. Khi bỏ Rainfall, macro F1 tăng từ 0,75622 lên 0,75679 và AUC giảm từ 0,86680 xuống 0,86654. RainToday vẫn giữ thông tin về việc lượng mưa vượt 1 mm. Refit trên 113.701 dòng phát triển mất khoảng 55,39 giây với E8 bỏ Rainfall, so với 1,27 giây cho baseline. Phần tham chiếu k-NN giới hạn 6.000 hàng, còn classifier fit toàn bộ train đã biến đổi. Vì các fold thời gian có train chồng lấp và holdout từng được xem, các chênh lệch là bằng chứng mô tả trong nghiên cứu này. [Pipeline đã khóa và đánh giá holdout](weather/04_ablation_pipeline.ipynb)

### Phạm vi dự báo và kiểm toán

Trên 142.017 cặp trạm/ngày liên tiếp có nhãn so sánh được, RainTomorrow khớp 100% với RainToday của ngày kế tiếp. Trên 142.199 dòng đủ dữ liệu, RainToday khớp 100% với điều kiện Rainfall > 1 mm. Ghép ngày chỉ phục vụ kiểm chứng ngữ nghĩa nhãn trong EDA. Date phục vụ chia thời gian. RainTomorrow và các cột dựa trên kết quả tương lai như RISK_MM được loại khỏi đầu vào.

BOM công bố các cửa sổ quan trắc khác nhau cho ngày ghi nhận. Nắng và gió giật cực đại thường được tổng hợp đến nửa đêm. Mưa, bốc hơi và nhiệt độ tối thiểu thường được tổng hợp đến 9 giờ; cực đại nhiệt độ được tính trong cửa sổ 24 giờ bắt đầu lúc 9 giờ. CSV thiếu thời điểm phát hành và metadata chi tiết theo trạm, nên sử dụng đủ thuộc tính chỉ đo hiệu năng hồi cứu với hồ sơ đã tổng hợp. Đối chứng 15 giờ giữ địa điểm và các trường 9am/3pm để đo độ nhạy theo tập thuộc tính. [Ghi chú quan trắc BOM](https://www.bom.gov.au/climate/dwo/IDCJDW0000.shtml)

Các mô hình chọn bằng CV chỉ fit biến đổi trên train của từng fold. Target encoding dùng nhãn những block trước đã qua khoảng trống một ngày, với prior 0,5 cho block đầu. PCA, t-SNE và UMAP chỉ dùng tập phát triển cho phân tích khám phá. SMOTE, ADASYN và under-sampling chỉ tác động vào ma trận train. Các phép kiểm tra trong Chương 04 đối chiếu khoảng trống, khóa trạm/ngày, số dòng và hành vi encoder khi thay đổi nhãn validation hoặc nhãn ở block tương lai.

Holdout từ 10/11/2015 đã được đánh giá ở các vòng trước, trong đó có lần sửa scaling. Đây là kỳ lịch sử đã quan sát. Điểm của lần chạy này có giá trị đối chiếu và cần dữ liệu thực sự mới để xác nhận khả năng tổng quát độc lập. Nếu dùng để dự báo vận hành, cần kiểm tra thời điểm phát hành mỗi biến và khả năng cửa sổ đo giao với khoảng nhãn mưa. [Kiểm toán và kết quả holdout](weather/04_ablation_pipeline.ipynb)


## IMDb

### Chất lượng dữ liệu, độ dài và Zipf

IMDb có 50.000 review tiếng Anh có nhãn, chia 25.000 train và 25.000 test, cân bằng giữa hai lớp ở mỗi split. Có 96 dòng trùng văn bản gốc trong train và 199 trong test. Sau chuẩn hóa nhẹ, hai số tăng lên 98 và 201. Có 123 văn bản chung giữa hai tập, không phát hiện khóa xung đột nhãn. Giữ các dòng trùng trong benchmark chính thức và gom khóa trùng vào cùng fold trong CV. Báo cáo thêm độ nhạy trên 24.877 dòng test không có khóa xuất hiện trong train. Văn bản gần trùng vẫn có thể tồn tại. [EDA và kiểm tra dữ liệu](imdb/05_eda.ipynb) {cite:p}`maas2011`

Median độ dài là 177 từ ở cả hai lớp. Mann–Whitney sau hiệu chỉnh Holm cho p = 1,00 đối với số từ và ký tự, và p ≈ 1,94 × 10⁻¹³ đối với số câu. Rank-biserial của số câu là −0,055, với median 10 ở cả hai lớp. Khác biệt thứ hạng có quy mô nhỏ và không cung cấp dấu hiệu phân loại mạnh khi xét riêng độ dài.

TTR train là 0,01418 trên 84.174 type và 5.934.549 token. Khi cố định ngân sách 100.000 token, TTR mẫu lớp dương là 0,12604, còn lớp âm là 0,11863. Zipf exponent ở hạng 10–1.000 là 1,062 trên toàn train, 1,078 ở lớp âm và 1,057 ở lớp dương. Ở vùng hạng từ 10.000, exponent toàn train lên 1,812. Khoảng 40,3% type chỉ xuất hiện một lần. R² cao trong miền giữa không đủ để khẳng định luật lũy thừa trên cả dải hạng. Word cloud tự bố trí glyph bằng Matplotlib. Hình và bảng top từ cho thấy các từ như movie, film và good phổ biến chung, còn token br phản ánh markup. [Top từ, word clouds, TTR và đồ thị Zipf](imdb/05_eda.ipynb) {cite:p}`zipf1949`

### Chuẩn hóa, OOV và biến đổi hình thái

Lowercasing giảm vocabulary bề mặt 18,83%. Bỏ HTML làm độ dài trung bình giảm từ khoảng 239,01 xuống 234,93 token. URL và mention xuất hiện thưa. Pipeline aggressive giữ nội dung hashtag và điểm nguyên hoặc thập phân như 10/10 và 8.5/10. Trong 120 review train có điểm dạng thập phân trên một mẫu số nguyên, cả ba cách làm sạch đều giữ trọn các điểm này thành token trước khi lọc từ hiếm. Kết quả Logistic Regression cho F1 dương 0,88160 với minimal và 0,88226 với aggressive. Tách contraction đạt 0,88259. Khoảng cách này nhỏ so với độ lệch chuẩn theo fold.

| Tokenizer | Vocabulary quan sát trên train | Token trung bình trên test | OOV trên test |
|---|---:|---:|---:|
| Treebank word | 150.548 | 251,84 | 1,7209% |
| Punkt sentence | 302.641 | 12,21 | 96,7135% |
| Character | 178 | 1.271,48 | 0,00015% |
| Byte BPE | 7.886 | 315,23 | 0,00043% |

Character có tỷ lệ OOV thấp nhất theo đơn vị riêng và chuỗi dài nhất. Với Byte BPE, từ mới vẫn có thể được biểu diễn bằng mảnh byte. Vocabulary model có 8.000 mục. Có 34 occurrence thuộc token chưa xuất hiện trong chuỗi train đã mã hóa, và 0 occurrence được model mã hóa thành [UNK]. OOV của Punkt đo mức độ trùng nguyên câu.

Lọc stopwords tăng F1 dương của Naive Bayes từ 0,83743 lên 0,85581. Giữ từ phủ định đạt 0,85600. no, nothing và not có MI đáng kể trong nhóm bị loại bởi danh sách chuẩn. Với Logistic Regression, Porter, Snowball và WordNet lần lượt đạt F1 dương 0,87480, 0,87389 và 0,87925, thấp hơn baseline negation-aware 0,88053. Collision rate lần lượt 42,15%, 54,76% và 17,80%. Giảm kích thước từ vựng không tự động cải thiện phân loại. [Ảnh hưởng theo bước, OOV, MI và ablation](imdb/06_cleaning_tokenization.ipynb) {cite:p}`sennrich2016`

Với TF-IDF 1–2 và Linear SVM, macro F1 CV là 0,90558 cho minimal, 0,90638 cho expand và 0,90511 cho aggressive. Expand hơn minimal 0,00080 và thắng 3/5 fold. Theo ngưỡng 0,001 và thứ tự ưu tiên từ ít đến nhiều bước xử lý, chọn minimal.

### Biểu diễn, tách lớp và phân cụm

Mọi biểu diễn dùng minimal cleaning và cùng năm fold. Bảng dùng ma trận fit toàn train để đo độ thưa, số chiều và chi phí tạo feature. OOV là tỷ lệ **unigram train** bị loại khỏi vocabulary, không phải OOV test của tokenizer. MiniLM dùng subword nên thay bằng tỷ lệ review vượt giới hạn token. Macro F1 được tính từ dự đoán của Linear SVM fit riêng trong từng fold.

| Biểu diễn | Chiều | Sparsity | OOV train / giới hạn | Label silhouette | Macro F1 CV ± SD | ROC-AUC CV | Thời gian tạo ma trận train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BoW | 37.721 | 99,63% | 1,07% OOV | 0,00762 | 0,86126 ± 0,00465 | 0,93252 | 3,18 |
| TF-IDF unigram | 37.721 | 99,63% | 1,07% OOV | 0,00290 | 0,89418 ± 0,00508 | 0,95983 | 3,19 |
| TF-IDF 1–2 | 40.000 | 99,38% | 4,69% OOV | 0,00198 | 0,90558 ± 0,00617 | 0,96593 | 11,61 |
| TF-IDF 1–3 | 40.000 | 99,33% | 5,63% OOV | 0,00191 | 0,90458 ± 0,00670 | 0,96599 | 30,42 |
| Word2Vec CBOW | 100 | 0,00% | 1,50% OOV | 0,05463 | 0,81489 ± 0,00981 | 0,89417 | 67,74 (CUDA) |
| MiniLM | 384 | 0,58% | 41,14% vượt 256 token | 0,01881 | 0,81766 ± 0,00217 | 0,89973 | 16,76 (CUDA) |

BoW dùng bộ giải primal với cùng hàm mục tiêu squared hinge và $C=1$. Cả năm fold hội tụ trong 737–1.282 vòng, với macro F1 trung bình 0,86126. Khi đọc thời gian fit phải tính đến lựa chọn bộ giải.

Bigram nâng macro F1 trung bình khoảng 0,011 so với unigram. Từ điển giữ các cụm như not good và highly recommend, trong khi not worth watching nằm ngoài 40.000 feature của cả hai cấu hình nhiều n-gram. Thêm trigram tốn thêm thời gian và làm macro F1 trung bình giảm 0,00100. CBOW tự huấn luyện bằng PyTorch cho macro F1 CV 0,81489 và silhouette theo nhãn 0,05463. Chênh lệch cosine nội lớp–chéo lớp là 0,00482. Các ví dụ từ gần nhất trong notebook minh họa cách embedding nhóm từ có ngữ cảnh tương tự. Silhouette đo cấu trúc khoảng cách toàn cục theo nhãn, còn bộ phân loại học hướng phân tách có giám sát. [Không gian đặc trưng và chỉ số từng fold](imdb/07_vectorization_evaluation.ipynb) {cite:p}`salton1988,mikolov2013,reimers2019`

Trên 2.400 cặp được đối chiếu giữa các biểu diễn, MiniLM có chênh nội lớp–chéo lớp trung bình khoảng 0,00950, lớn hơn khoảng 0,00091 của TF-IDF 1–2. MiniLM cũng có silhouette cụm 0,03039 so với 0,00233, nhưng có ARI 0,02786 và NMI 0,02106, đều thấp hơn TF-IDF (0,04156 và 0,03024). Các cụm chỉ khớp yếu với sentiment. Truncation ở 41,14% train có thể mất phần kết review và cần được xem xét khi so diễn giải. Thử chunking có thể tách tác động của giới hạn input khỏi tác động của biểu diễn trong một nghiên cứu tiếp theo.

### Pipeline đã khóa và phân tích lỗi

Chọn **minimal cleaning → TF-IDF unigram + bigram → Linear SVM**. Trong sáu biểu diễn so sánh với minimal cleaning, TF-IDF 1–2 đạt macro F1 CV cao nhất. Trong đối chứng riêng về làm sạch, expand cao hơn minimal 0,00080. Nhóm giữ minimal theo ngưỡng lựa chọn 0,001 đã đặt. Mô hình dùng được với review mới qua pipeline scikit-learn. Độ chính xác có giám sát, chi phí vector hóa và khả năng truy vết cụm từ hỗ trợ lựa chọn.

| Kỳ đánh giá | Số dòng | Accuracy | Precision dương | Recall dương | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Official test | 25.000 | 0,89948 | 0,90099 | 0,89760 | 0,89948 | 0,96432 |
| Không có khóa trùng train | 24.877 | 0,89898 | 0,90076 | 0,89737 | 0,89898 | 0,96404 |

Có 1.233 false positive và 1.280 false negative. Trường hợp 4192 pha trộn từ khen với mô-típ *so bad it's good*, bất đồng với nhãn âm. Review 5241 nằm gần biên phân loại. Người viết nhắc lại cảm giác yêu thích bộ phim lúc nhỏ trước khi chuyển sang chê phim sau lần xem lại. Trường hợp 16250 mở đầu bằng tranh luận định nghĩa và là một false negative dài. Trường hợp 21980 tập trung vào giá mua, có từ kéo dài và ít câu đánh giá phim trực tiếp. Đối chiếu theo nhãn thật cho thấy unigram OOV cao hơn ở nhóm sai trong cả hai lớp. Lớp âm có 5,52% ở nhóm sai và 4,37% ở nhóm đúng, còn lớp dương lần lượt là 5,30% và 5,03%. OOV tính từ vocabulary đã fit của chính TF-IDF 1–2. Đây là các ví dụ chẩn đoán. Regex phủ định, mỉa mai và chuyển ý chỉ sàng lọc ứng viên và chưa đủ để đo nguyên nhân lỗi.

Các bước học từ vựng, IDF và Word2Vec chỉ fit trên fold train. CV gom review trùng chuẩn hóa và ước lượng hiệu năng trên dữ liệu cùng benchmark. Test phục vụ kiểm tra OOV, độ nhạy theo overlap và đánh giá pipeline đã khóa. Biểu diễn MiniLM đóng băng có thể cache độc lập theo review. Mô hình pretrained có lịch sử dữ liệu huấn luyện bên ngoài benchmark mà thí nghiệm này không kiểm toán được. Kết luận giới hạn ở review IMDb tiếng Anh và thiết kế hiện tại. [Phân cụm, test và ví dụ lỗi](imdb/07_vectorization_evaluation.ipynb)

## Thảo luận giữa hai miền

| Khía cạnh | WeatherAUS | IMDb |
|---|---|---|
| Chất lượng dữ liệu | Phép đo thiếu theo trạm và cực trị khí tượng | Markup, từ hiếm và review trùng |
| Biểu diễn | Thuộc tính số và phân loại, one-hot mở rộng số chiều | Vector thưa theo từ/cụm từ và embedding dày |
| Kiểm soát rò rỉ | Chia theo ngày, chừa thời gian cho chân trời nhãn | Gom review trùng, fit từ điển riêng trong từng fold |
| Giảm độ phức tạp | Chọn trên ordinal và bỏ từng thuộc tính gốc trong pipeline one-hot | Giảm vocabulary qua bộ lọc, stopwords và hình thái |

Cực trị có thể là dấu hiệu mưa thật, tương tự phủ định và dấu câu có thể mang sắc thái trong review. Cả hai bộ dữ liệu cho thấy tiêu chí nội tại và mục tiêu dự báo có thể dẫn đến các lựa chọn khác nhau. RMSE mô tả sai số tái tạo giá trị được che, còn silhouette mô tả cấu trúc khoảng cách. Các chỉ số này bổ sung cho kết quả CV.

Dùng chênh lệch theo fold và SD để mô tả độ ổn định. Các fold chia sẻ dữ liệu huấn luyện, nên SD giữa fold có ý nghĩa mô tả. Chi phí WeatherAUS phản ánh thời gian tìm lân cận của k-NN. MiniLM dùng thời gian encode đã lưu từ lần chạy CUDA. CBOW chạy trên CUDA và thời gian trong bảng gồm cả huấn luyện. BoW và TF-IDF chạy trên CPU. Các số giây mô tả quy trình đã chạy trên từng thiết bị.

## Hai pipeline được chọn

```{mermaid}
flowchart TD
  WA["WeatherAUS: 20 thuộc tính, bỏ Rainfall"] --> WT["Chia theo ngày và chừa khoảng đệm"]
  WT --> WK["k-NN và Standard Scaling cho biến số"]
  WT --> WO["Missing và one-hot cho biến phân loại"]
  WK --> WL["Logistic Regression"]
  WO --> WL
  IM["IMDb: review tiếng Anh"] --> IT["Chuẩn hóa nhẹ"]
  IT --> IF["TF-IDF unigram + bigram, fit trên train"]
  IF --> IL["Linear SVM"]
```

## Giới hạn và hướng kiểm tra tiếp theo

- WeatherAUS cần một kỳ tương lai mới cùng thời điểm phát hành từng phép đo để xác nhận hiệu năng vận hành. Mặt nạ MCAR chưa mô phỏng được thiếu dữ liệu theo trạm.
- Với IMDb, khóa chuẩn hóa có thể bỏ sót near-duplicate. Lemmatization theo loại từ và đối chứng MiniLM chia đoạn sẽ kiểm tra riêng tác động của ngữ cảnh ngữ pháp và cắt ngắn review.

## Kết luận

WeatherAUS giữ lại cực trị vì IQR gắn cờ ngày mưa thường xuyên. Pipeline k-NN và one-hot giữ 20 thuộc tính, đạt macro F1 CV 0,75457. Với IMDb, đơn vị token chi phối OOV, còn unigram + bigram đem lại mức tăng có thể đo được so với unigram. Hai pipeline được chọn bằng CV và có bằng chứng riêng về chi phí, độ ổn định và phạm vi áp dụng.

## Tài liệu tham khảo

```{bibliography}
```
