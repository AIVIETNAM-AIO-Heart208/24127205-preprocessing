# Tiền xử lý dữ liệu bảng và văn bản

**Nguyễn Văn Minh** · MSSV 24127205

[Mã nguồn và hướng dẫn chạy](https://github.com/AIVIETNAM-AIO-Heart208/24127205-preprocessing#readme)

Đồ án môn **Khai phá dữ liệu** đo tác động của tiền xử lý lên hai bài toán. WeatherAUS khảo sát giá trị thiếu, ngoại lai và thuộc tính để dự báo nhãn mưa ngày kế tiếp từ hồ sơ ngày đã tổng hợp. IMDb khảo sát chuẩn hóa, biểu diễn và phân loại cảm xúc.

| Bộ dữ liệu | Quy mô | Thiết kế đánh giá |
|---|---:|---|
| WeatherAUS | 145.460 dòng | CV mở rộng theo ngày có khoảng đệm và holdout lịch sử |
| IMDb | 50.000 review có nhãn | CV phân tầng theo nhóm review trùng và test chính thức |

WeatherAUS chọn k-NN và one-hot với 20 thuộc tính sau khi đối chứng trên 5 fold theo ngày. IMDb chọn TF-IDF unigram + bigram với Linear SVM. Báo cáo trình bày bằng chứng, chi phí và phạm vi của từng lựa chọn.

- [WeatherAUS](weather/01_eda.ipynb) đi từ EDA đến ablation và chọn pipeline cho dữ liệu bảng.
- [IMDb](imdb/05_eda.ipynb) gồm EDA, chuẩn hóa và tokenization, rồi so sánh biểu diễn lexical và ngữ nghĩa trên cùng năm fold.
- [Báo cáo so sánh](report.md) tổng hợp kết quả và giới hạn của từng bài toán.
