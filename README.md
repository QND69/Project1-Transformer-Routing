# Nghiên cứu và cài đặt mô hình học sâu Transformer cho bài toán tối ưu hóa lộ trình TSP và CVRP

**Đồ án Project 1 — Giai đoạn 2**

- **Sinh viên thực hiện:** Nguyễn Đức Quang — MSSV: `202416327`
- **Giảng viên hướng dẫn:** TS. Đỗ Tuấn Anh
- **Đơn vị:** Trường Công nghệ Thông tin và Truyền thông (SoICT), Đại học Bách Khoa Hà Nội

---

## 1. Giới thiệu

Dự án nghiên cứu và cài đặt mô hình học sâu dựa trên kiến trúc **Transformer (Attention Model)** theo bài báo _"Attention, Learn to Solve Routing Problems!"_ (Kool et al., ICLR 2019) để giải quyết hai bài toán tối ưu tổ hợp kinh điển:

- **TSP (Traveling Salesperson Problem):** Tìm chu trình ngắn nhất đi qua tất cả $N$ thành phố đúng một lần và quay lại điểm xuất phát.
- **CVRP (Capacitated Vehicle Routing Problem):** Mở rộng của TSP với một kho hàng (Depot), nhu cầu giao hàng của từng khách và giới hạn tải trọng xe ($Q = 30$ với $N = 20$; $Q = 40$ với $N = 50$).

### Điểm nổi bật của cài đặt

- **Encoder:** Sử dụng 3 tầng Multi-Head Self-Attention (`d_model = 128`, `n_heads = 8`, không dùng Positional Encoding do tính bất biến thứ tự của tập tọa độ).
- **Decoder:** Sinh lộ trình theo cơ chế tự hồi quy (Autoregressive) kết hợp **Context Embedding** và **Dynamic Masking** đảm bảo 100% lời giải sinh ra thỏa mãn ràng buộc hợp lệ.
- **Huấn luyện:** Sử dụng Học tăng cường (**REINFORCE kết hợp Greedy Rollout Baseline**) trên GPU T4 của Google Colab.
- **Đối chứng & Trực quan hóa:** Đánh giá so sánh với **Nearest Neighbor** và **Google OR-Tools (Guided Local Search)**, đi kèm ứng dụng web tương tác bằng **Streamlit**.

---

## 2. Cấu trúc thư mục

```text
Project1-Transformer-Routing/
├── weights/                  # Trọng số mô hình đã huấn luyện (.pt)
│   ├── tsp20.pt
│   ├── tsp50.pt
│   ├── cvrp20.pt
│   └── cvrp50.pt
├── model.py                  # Kiến trúc AttentionModel (Transformer Encoder-Decoder cho TSP & CVRP)
├── baselines.py              # Thuật toán đối chứng Nearest Neighbor và Google OR-Tools
├── evaluate.py               # Chương trình chạy benchmark so sánh trên 100 bản đồ ngẫu nhiên
├── app.py                    # Ứng dụng web Streamlit trực quan hóa và so sánh lộ trình
├── requirements.txt          # Danh sách thư viện Python cần thiết
├── .gitignore
└── README.md
```

---

## 3. Hướng dẫn cài đặt và chạy thử

### Bước 1: Cài đặt môi trường

Yêu cầu Python 3.10+.

```bash
# Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Cài đặt các thư viện phụ thuộc
pip install -r requirements.txt
```

### Bước 2: Chạy đánh giá thực nghiệm (Benchmark)

```bash
python evaluate.py
```

### Bước 3: Chạy ứng dụng trực quan hóa lộ trình

```bash
streamlit run app.py
```

Sau khi chạy, mở trình duyệt tại địa chỉ `http://localhost:8501` để chọn bài toán (`TSP`/`CVRP`), số điểm (`20`/`50`), chế độ giải mã (`Greedy`/`Sampling B=64`) và thay đổi `Random Seed` để quan sát trực tiếp lộ trình so sánh giữa Google OR-Tools và Transformer.

---

## 4. Kết quả thực nghiệm bước đầu

Các thuật toán được đánh giá trên cùng một tập **100 bản đồ ngẫu nhiên** (`seed = 42`, tọa độ phân bố đều trong $[0, 1]^2$) trên CPU. Độ lệch (Gap) được tính so với mốc **Google OR-Tools**.

### TSP-20 (N = 20)

| Phương pháp               | Độ dài TB | Gap vs OR-Tools | Thời gian TB/bản đồ |
| :------------------------ | :-------: | :-------------: | :-----------------: |
| Nearest Neighbor          |  4.5588   |     +17.44%     |       0.36 ms       |
| Google OR-Tools           |  3.8817   |      0.00%      |      51.25 ms       |
| Transformer (Greedy)      |  4.0114   |     +3.34%      |       8.71 ms       |
| Transformer (Sampling 64) |  3.9136   |     +0.82%      |      28.60 ms       |

### TSP-50 (N = 50)

| Phương pháp               | Độ dài TB | Gap vs OR-Tools | Thời gian TB/bản đồ |
| :------------------------ | :-------: | :-------------: | :-----------------: |
| Nearest Neighbor          |  6.9809   |     +18.20%     |       0.92 ms       |
| Google OR-Tools           |  5.9060   |      0.00%      |      51.15 ms       |
| Transformer (Greedy)      |  6.4352   |     +8.96%      |      20.30 ms       |
| Transformer (Sampling 64) |  6.1919   |     +4.84%      |      84.12 ms       |

### CVRP-20 (N = 20, Q = 30)

| Phương pháp               | Độ dài TB | Gap vs OR-Tools | Thời gian TB/bản đồ |
| :------------------------ | :-------: | :-------------: | :-----------------: |
| Nearest Neighbor          |  8.0261   |     +26.39%     |       0.84 ms       |
| Google OR-Tools           |  6.3505   |      0.00%      |      101.11 ms      |
| Transformer (Greedy)      |  6.8491   |     +7.85%      |      16.54 ms       |
| Transformer (Sampling 64) |  6.4386   |     +1.39%      |      41.91 ms       |

### CVRP-50 (N = 50, Q = 40)

| Phương pháp               | Độ dài TB | Gap vs OR-Tools | Thời gian TB/bản đồ |
| :------------------------ | :-------: | :-------------: | :-----------------: |
| Nearest Neighbor          |  13.7830  |     +22.49%     |       4.31 ms       |
| Google OR-Tools           |  11.2520  |      0.00%      |      102.17 ms      |
| Transformer (Greedy)      |  12.4175  |     +10.36%     |      34.90 ms       |
| Transformer (Sampling 64) |  11.7017  |     +4.00%      |      112.37 ms      |

### Nhận xét ngắn gọn

- **Chất lượng lời giải:** Mô hình Transformer vượt trội rõ rệt so với heuristic Nearest Neighbor trên cả 4 cấu hình và tiệm cận rất sát Google OR-Tools khi sử dụng `Sampling 64` (chỉ lệch `+0.82%` với TSP-20 và `+1.39%` với CVRP-20).
- **Tốc độ xử lý:** Chế độ `Greedy` cho tốc độ suy luận rất nhanh (nhanh hơn OR-Tools từ 3 đến 6 lần). Với quy mô 50 điểm, việc huấn luyện thêm số lượng epoch và tăng batch size sẽ giúp tiếp tục giảm Gap xuống thấp hơn nữa.

---

## 5. Tài liệu tham khảo chính

1. Kool, W., van Hoof, H., & Welling, M. (2019). _Attention, Learn to Solve Routing Problems!_ International Conference on Learning Representations (ICLR).
2. Vaswani, A., et al. (2017). _Attention Is All You Need_. NeurIPS.
3. Google OR-Tools Routing Library: https://developers.google.com/optimization/routing
