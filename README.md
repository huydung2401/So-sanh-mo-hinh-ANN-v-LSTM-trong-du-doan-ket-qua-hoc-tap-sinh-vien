# So sánh ANN và LSTM trong Dự đoán Kết quả Học tập Sinh viên

## Mô tả

Dự án so sánh hiệu năng hai kiến trúc mạng nơ-ron trong bài toán phân loại kết quả học tập:

| Mô hình | Mô tả |
|---------|-------|
| **ANN** | Mạng nơ-ron truyền thẳng (Dense 128→64→32→3) |
| **LSTM** | Long Short-Term Memory, coi vector đặc trưng như chuỗi 1D |

**Nhãn phân loại (G3):**
- `0` — Fail: G3 < 10
- `1` — Pass: 10 ≤ G3 < 15
- `2` — Good: G3 ≥ 15

---

## Cấu trúc thư mục

```
student-lstm/
├── data/
│   ├── raw/
│   │   └── mat2.csv          ← Dữ liệu gốc
│   └── processed/            ← Dữ liệu đã xử lý (.npy)
├── models/
│   ├── ann_model.keras       ← Mô hình ANN đã lưu
│   ├── lstm_model.keras      ← Mô hình LSTM đã lưu
│   └── scaler.pkl            ← StandardScaler
├── results/
│   ├── plots/                ← Biểu đồ PNG
│   ├── training_history.json ← Lịch sử huấn luyện
│   ├── comparison_report.txt ← Báo cáo so sánh
│   └── predictions.csv       ← Kết quả dự đoán
├── src/
│   ├── preprocess.py         ← Tiền xử lý dữ liệu
│   ├── train.py              ← Huấn luyện & so sánh
│   └── predict.py            ← Dự đoán sinh viên mới
├── requirements.txt
└── README.md
```

---

## Cài đặt

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## Sử dụng

### 1. Tiền xử lý dữ liệu
```bash
python src/preprocess.py
```

### 2. Huấn luyện & So sánh mô hình
```bash
python src/train.py
```

Kết quả xuất ra:
- `results/plots/training_curves.png`     — đường cong Loss/Accuracy
- `results/plots/confusion_matrices.png`  — ma trận nhầm lẫn
- `results/plots/metrics_comparison.png`  — so sánh chỉ số
- `results/plots/class_distribution.png`  — phân phối lớp
- `results/comparison_report.txt`         — báo cáo đầy đủ

### 3. Dự đoán sinh viên mới
```bash
# Dùng 3 sinh viên mẫu tích hợp
python src/predict.py

# Dùng file CSV của bạn
python src/predict.py --csv data/raw/mat2.csv

# Chỉ dùng mô hình ANN
python src/predict.py --model ann
```

---

## Kiến trúc mô hình

### ANN
```
Input(n_features)
  → Dense(128, relu) + BatchNorm + Dropout(0.3)
  → Dense(64, relu)  + BatchNorm + Dropout(0.2)
  → Dense(32, relu)  + Dropout(0.1)
  → Dense(3, softmax)
```

### LSTM
```
Input(n_features)
  → Reshape(n_features, 1)
  → LSTM(64, return_sequences=True)
  → LSTM(32)
  → Dense(32, relu) + Dropout(0.2)
  → Dense(3, softmax)
```

---

## Đặc trưng đầu vào

| Nhóm | Đặc trưng |
|------|-----------|
| Số liệu | age, Medu, Fedu, traveltime, studytime, failures, famrel, freetime, goout, Dalc, Walc, health, absences, **G1, G2** |
| Nhị phân | schoolsup, famsup, paid, activities, nursery, higher, internet, romantic |
| Phân loại | school, sex, address, famsize, Pstatus, Mjob, Fjob, reason, guardian |

> **Lưu ý:** G1 (điểm kỳ 1) và G2 (điểm kỳ 2) là đặc trưng quan trọng nhất để dự đoán G3.

---

## Tham khảo

- Dataset: [Student Performance – UCI ML Repository](https://archive.ics.uci.edu/dataset/320/student+performance)
- P. Cortez and A. Silva. *Using Data Mining to Predict Secondary School Student Performance.* EUROSIS, 2008.