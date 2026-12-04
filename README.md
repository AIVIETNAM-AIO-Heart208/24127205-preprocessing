# Tiền xử lý Rain in Australia và IMDb

Đồ án môn Khai phá dữ liệu đo tác động của tiền xử lý lên dự báo mưa với WeatherAUS và phân loại cảm xúc với IMDb.

| Thông tin | Giá trị |
|---|---|
| Họ tên | Nguyễn Văn Minh |
| MSSV | 24127205 |
| Jupyter Book | [Đọc bản đã xuất bản](https://aivietnam-aio-heart208.github.io/24127205-preprocessing/) |
| Báo cáo | [Kết quả, so sánh và giới hạn](book/report.md) |

## Cấu trúc

- `book/weather/` và `book/imdb/` chứa bảy notebook. Mục lục nằm trong `book/myst.yml`.
- `src/preprocessing/` chứa mã Python dùng chung. Notebook import trực tiếp từ package này.
- `data/raw/` và `data/processed/` dành cho dữ liệu cục bộ. Git bỏ qua cả hai thư mục.

## Nguồn dữ liệu

- Rain in Australia gồm các quan sát theo ngày và địa điểm, với nhãn `RainTomorrow`. Khi triển khai, dùng cùng một mốc thời gian chia train/test trong các chương WeatherAUS. [Kaggle](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)
- IMDb gồm 50.000 đánh giá phim có nhãn. Giữ hai tập chính thức và học từ vựng trên tập train. [Hugging Face](https://huggingface.co/datasets/stanfordnlp/imdb)

## Chạy trên Windows

Từ thư mục gốc, dùng Python 3.11 và Node.js 22 cho Jupyter Book. Các lệnh sau chạy trong PowerShell.

```powershell
git clone https://github.com/AIVIETNAM-AIO-Heart208/24127205-preprocessing.git
cd 24127205-preprocessing
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m ruff check src tests
python -m ruff format --check src tests
python -m pytest -q
python -m ipykernel install --sys-prefix --name python3
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 book/weather/*.ipynb book/imdb/*.ipynb
cd book
jupyter book build --html
```

Để xem trước, chạy `python -m http.server 8000 --directory _build/html` từ thư mục `book/` và mở `http://localhost:8000`.

Trang mở đầu sau khi build nằm ở `book/_build/html/index.html`. Để tái lập riêng phần A, chạy lệnh nbconvert phía trên với `book/weather/*.ipynb`. Lần đầu cần mạng để tải CSV công khai từ Kaggle. Chương 01 in SHA-256 để đối chiếu phiên bản. Các chương tải dữ liệu độc lập thông qua package cài editable. Kết quả và hình nằm trong output notebook.

### Thí nghiệm WeatherAUS

Chương 01 kiểm tra điều kiện đề bài, phân phối, tương quan và MCAR. Chương 02 so sánh điền khuyết, ngoại lai và scaling. Chương 03 phân tích VIF, lựa chọn đặc trưng, giảm chiều và đối chứng tái cân bằng trên ordinal. Chương 04 so sánh năm encoder và lần lượt bỏ từng thuộc tính trong pipeline k-NN và one-hot. CV chọn bỏ Rainfall, giữ 20 thuộc tính cho lần đánh giá trên holdout lịch sử. Chạy cả bốn chương WeatherAUS bằng wildcard ở trên; k-NN và giảm chiều là các phần tốn thời gian nhất. Các tham số chia mẫu chính nằm trong `src/preprocessing/config.py`. Máy thực nghiệm có khoảng 16 GB RAM, 16 luồng logic. Kernel giới hạn BLAS ở một luồng để tránh song song lồng nhau.

Chỉ dùng tập phát triển để chọn phương pháp. Các fold cách nhau tối thiểu một ngày trống; mọi dòng cùng ngày ở cùng phía. Các mẫu ngẫu nhiên đều có seed 42, được sắp lại theo ngày. Kết quả trên mẫu có sai số lấy mẫu và có thể khác kết quả dùng toàn bộ trạm/ngày.

Chương 04 giới hạn k-NN ở tối đa 6.000 hàng tham chiếu từ train trong mỗi lần fit. Giới hạn này giữ nguyên số dòng chấm điểm và áp dụng cả khi refit. Holdout lịch sử đã được xem ở các vòng trước. Các điểm trên đó dùng để đối chiếu sau khi khóa cấu hình bằng CV. Bài toán đầy đủ là đánh giá hồi cứu trên bản ghi ngày đã tổng hợp.

UMAP dùng đồ thị thưa NumPy/SciPy, tìm láng giềng bằng scikit-learn và tối ưu tọa độ bằng mã trong dự án. Binary Encoding và kiểm định Little cũng dùng NumPy/SciPy. Quy trình tải CSV dùng thư viện chuẩn Python. Phiên bản phụ thuộc trực tiếp nằm trong `requirements.txt`.

## Tái lập phần IMDb

Chương 05 phân tích độ dài, độ phong phú từ vựng và Zipf. Chương 06 đánh giá chuẩn hóa, OOV trên test chính thức, stopwords và biến đổi hình thái. Chương 07 so sánh sáu biểu diễn, K-Means, Linear SVM và pipeline cuối. Tải corpus và trọng số theo revision cố định. NLTK lấy Punkt và WordNet trong lần chạy đầu. Corpus, tài nguyên NLP và embedding được cache bên dưới `data/`.

```powershell
python -m pytest -q
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 book/imdb/*.ipynb
```

Các thí nghiệm chính dùng đủ 25.000 review train, năm fold phân tầng theo nhóm review trùng và 25.000 review test. Word cloud bố trí glyph bằng Matplotlib. Word2Vec huấn luyện CBOW với negative sampling bằng PyTorch. CBOW và MiniLM dùng CUDA nếu có, còn CPU chạy lâu hơn. Seed cố định kiểm soát lấy mẫu và khởi tạo CBOW. Phép cộng gradient trên GPU có thể làm số đo dao động nhẹ giữa các lần chạy. Trên môi trường CUDA 12.8 tương thích, có thể cài wheel từ `https://download.pytorch.org/whl/cu128` trước khi cài requirements. Book build từ output notebook đã lưu.

## GitHub Pages

Trong Settings → Pages của repo GitHub cá nhân, chọn GitHub Actions. Khi có push lên `main`, workflow cài môi trường CPU, chạy lint và unit tests, kiểm tra cú pháp cùng output notebook đã lưu, rồi build và triển khai HTML. Để tái lập toàn bộ phép đo, dùng lệnh chạy notebook ở trên. Mã, bảng và hình của mỗi thí nghiệm nằm trong chương tương ứng.
