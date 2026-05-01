# 🚀 Datathon 2026 - HcmDataEXPLORER Project

Dự án này trình bày toàn bộ quy trình từ **phân tích dữ liệu (EDA)**, **tiền xử lý**, đến **xây dựng mô hình dự báo** cho bài toán dự đoán:

* 📈 **Revenue (Doanh thu)**
* 💰 **COGS (Giá vốn)**

trong cuộc thi **Datathon 2026**.

---

# 📂 Project Structure

```
├── Phần 1_Trả lời câu hỏi.ipynb
├── Phần 2_EDA.ipynb
├── Phần 2_Data_Preprocessing.ipynb
├── Phần 3_pipeline.py
├── Phần 3_explainability.py
├── submission.csv
└── README.md
```

### 📌 Mô tả chi tiết

* **Phần 1_Trả lời câu hỏi.ipynb**
  → Giải quyết các câu hỏi nghiệp vụ từ dataset

* **Phần 2_EDA.ipynb**
  → Phân tích khám phá dữ liệu (EDA), trực quan hóa xu hướng & lợi nhuận

* **Phần 2_Data_Preprocessing.ipynb**
  → Làm sạch dữ liệu, xử lý missing, chuẩn hóa logic kinh doanh

* **Phần 3_pipeline.py**
  → Pipeline chính để huấn luyện mô hình Hybrid (XGBoost + CatBoost)

* **Phần 3_explainability.py**
  → Phân tích Feature Importance và SHAP

* **submission.csv**
  → Kết quả dự đoán cuối cùng

---

# 🛠 Requirements

Yêu cầu Python **3.8+** và các thư viện:

* pandas
* numpy
* matplotlib
* seaborn
* xgboost
* catboost
* scikit-learn
* optuna
* shap

### 📦 Cài đặt nhanh

```bash
pip install pandas numpy matplotlib seaborn xgboost catboost scikit-learn optuna shap
```

---

# 🚀 How to Reproduce Results

## 🔹 Bước 1: EDA & Data Preprocessing

Chạy lần lượt các notebook:

1. `Phần 1_Trả lời câu hỏi.ipynb`
2. `Phần 2_EDA.ipynb`
3. `Phần 2_Data_Preprocessing.ipynb`

👉 Mục tiêu:

* Hiểu dữ liệu
* Kiểm tra logic nghiệp vụ
* Chuẩn bị feature

---

## 🔹 Bước 2: Train Model Pipeline

Chạy file:

```bash
python "Phần 3_pipeline.py"
```

### 📌 Pipeline bao gồm:

* **Detrending**
  → Khử xu hướng doanh thu bằng Linear Trend (2018–2022)

* **Hybrid Modeling**

  * Direct Forecasting (dài hạn)
  * Recursive Forecasting (ngắn hạn)

* **Ensemble**

  * XGBoost (multi-seed)
  * CatBoost
  * Feature Bagging

* **Blending**
  → Sigmoid Hadapt để tối ưu kết quả dự báo

👉 Output:

```
submission.csv
```

---

## 🔹 Bước 3: Model Explainability

```bash
python "Phần 3_explainability.py"
```

### 📊 Kết quả:

* SHAP plots
* Feature importance
* Các yếu tố ảnh hưởng:

  * Tet Holiday Distance
  * Weekly Seasonality
  * Revenue Lag Features

---

# 💡 Modeling Strategy

## 🔸 1. Linear Trend Detrending

* Giải quyết vấn đề **extrapolation kém của GBDT**
* Tách xu hướng dài hạn khỏi dữ liệu

---

## 🔸 2. Feature Engineering

Bao gồm:

* Fourier Series (seasonality)
* Lag features
* Holiday features (Tết)
* Time-based features

---

## 🔸 3. Hybrid Model

Kết hợp:

* **Direct Model** → tốt cho near-term
* **Recursive Model** → tốt cho long-term

---

## 🔸 4. Ensemble Learning

* Multi-seed XGBoost
* CatBoost
* Feature Bagging

👉 Giảm variance + tăng stability

---

## 🔸 5. Sigmoid Hadapt Blending

* Gần hiện tại → ưu tiên Direct
* Xa tương lai → ưu tiên Recursive

---

## 🔸 6. Post-processing

* Scale theo `TARGET_MEAN`
* Tính **COGS** dựa trên quy luật năm chẵn/lẻ

---

# 📌 Notes

* Pipeline được tối ưu cho **time-series forecasting**
* Có thể cải thiện thêm bằng:

  * Deep Learning (LSTM, Transformer)
  * External data (macro, holidays nâng cao)

---


