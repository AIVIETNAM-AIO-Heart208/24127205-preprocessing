# Tiền xử lý Rain in Australia và IMDb

Khung đồ án cá nhân cho hai bài toán dự đoán mưa và phân loại cảm xúc.

| Thông tin | Giá trị |
|---|---|
| Họ tên | Chưa điền |
| MSSV | Chưa điền |
| GitHub Pages | Bổ sung sau lần xuất bản đầu tiên |

## Cấu trúc

- `book/weather/` và `book/imdb/` chứa sáu notebook. Mục lục nằm trong `book/myst.yml`.
- `src/preprocessing/` chứa mã Python dùng chung. Notebook import trực tiếp từ package này.
- `data/raw/` và `data/processed/` dành cho dữ liệu cục bộ. Git bỏ qua cả hai thư mục.

## Nguồn dữ liệu

- Rain in Australia gồm các quan sát theo ngày và địa điểm, với nhãn `RainTomorrow`. Khi triển khai, dùng cùng một mốc thời gian chia train/test trong cả ba chương. [Kaggle](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)
- IMDb gồm 50.000 đánh giá phim có nhãn. Giữ hai tập chính thức và học từ vựng trên tập train. [Hugging Face](https://huggingface.co/datasets/stanfordnlp/imdb)

## Chạy trên Windows

Từ thư mục gốc, dùng Python 3.11 và Node.js 22 cho Jupyter Book. Các lệnh sau chạy trong PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name python3
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 book/weather/*.ipynb book/imdb/*.ipynb
cd book
jupyter book build --html
```

Trang mở đầu sau khi build nằm ở `book/_build/html/index.html`. Hiện các notebook chứa đề cương và ô kiểm tra import. Bổ sung mã tải dữ liệu, thí nghiệm và diễn giải vào từng chương khi thực hiện đồ án.

## Xuất bản

Trong Settings → Pages của repo GitHub cá nhân, chọn GitHub Actions. Khi có push lên `main`, workflow chạy từng notebook bằng kernel mới, build HTML rồi triển khai book.
