# 🔍 EDA Notebook Audit — Datathon 2026

> **Đánh giá:** 4 notebooks hiện có vs. Rubric cuộc thi (60/100 điểm cho EDA)
> **Kết luận tổng:** Hiện tại đạt **~30-35/60 điểm** — cần bổ sung đáng kể để đạt 50+

---

## 📊 Tổng Quan 4 Notebooks

| # | Notebook | Cells | Charts | Focus | Kích thước |
|---|----------|-------|--------|-------|------------|
| 1 | `eda_01_full_dataset` | 31 (11 MD, 20 Code) | ~8 | Khám phá toàn bộ dataset | 1.7 MB |
| 2 | `eda_02_statistical_tests` | 27 (8 MD, 19 Code) | ~7 | Kiểm định thống kê revenue | 1.2 MB |
| 3 | `eda_03_data_quality` | 35 (22 MD, 13 Code) | ~10 | EDA chất lượng cao, 10 insights | 2.9 MB |
| 4 | `eda_04_training_check` | 19 (9 MD, 10 Code) | ~5 | Training window audit | 1.0 MB |

**Tổng: 31 charts, ~112 cells, ~6.8 MB**

---

## ✅ ĐÁNH GIÁ THEO RUBRIC

### 1. Visualization (15 điểm) — Hiện tại: ~9-10/15

| Tiêu chí | Trạng thái | Chi tiết |
|----------|------------|----------|
| Chart đa dạng | ✅ Tốt | Line, bar, heatmap, scatter, box, ACF/PACF, STL decomposition |
| Title mô tả insight | ⚠️ Trung bình | Một số title vẫn mang tính mô tả (e.g., "Revenue timeline") thay vì insight-driven |
| Axis labels + units | ✅ Tốt | Hầu hết charts đều có labels |
| Color palette nhất quán | ⚠️ Chưa tối ưu | Dùng default matplotlib, chưa có brand palette thống nhất |
| Số lượng charts phong phú | ✅ Tốt | 31 charts là đủ |
| Interactive plots (Plotly) | ❌ Thiếu hoàn toàn | Không có chart interactive nào |
| Summary Dashboard | ✅ Có | `fig10_summary_dashboard.png` trong NB03 |
| Map/Choropleth | ❌ Thiếu | Không có geographic visualization |

**Để lên 13-15đ cần:**
- Thêm 2-3 Plotly interactive charts
- Choropleth map cho geography
- Title insight-driven ("Revenue drops 40% in 2019 — Structural Break Detected")
- Custom color palette xuyên suốt

---

### 2. Chiều Sâu Phân Tích (25 điểm) — Hiện tại: ~14-16/25

#### Dimension Coverage (6 dimensions theo masterplan)

| Dimension | Covered? | Notebook | Depth |
|-----------|----------|----------|-------|
| 1. Revenue Time Series | ✅ Sâu | NB01, NB02, NB03 | ★★★★★ |
| 2. Promotions | ⚠️ Nông | NB01 (1 cell), NB03 (1 insight) | ★★☆☆☆ |
| 3. Customer Behavior | ⚠️ Nông | NB01 (1 cell), NB03 (1 insight) | ★★☆☆☆ |
| 4. Web Traffic | ⚠️ Nông | NB01, NB02 (lead-lag) | ★★★☆☆ |
| 5. Product & Inventory | ⚠️ Nông | NB01 (1 cell), NB03 (1 insight) | ★★☆☆☆ |
| 6. Geography & Logistics | ❌ **THIẾU** | Không có | ☆☆☆☆☆ |

#### 4-Level Analysis Framework

| Level | Trạng thái | Chi tiết |
|-------|------------|----------|
| **Descriptive** (What?) | ✅ Tốt | Tất cả dimensions đều có basic stats |
| **Diagnostic** (Why?) | ✅ Tốt cho Revenue | t-test, Welch, ADF, ACF/PACF, STL, structural break analysis |
| **Predictive** (What next?) | ⚠️ Yếu | Chỉ có OLS trend extrapolation, không có proper forecast |
| **Prescriptive** (Action?) | ❌ **THIẾU** | Không có actionable recommendations dựa trên data |

#### Statistical Rigor

| Test | Có? | Notebook |
|------|-----|----------|
| ADF (Stationarity) | ✅ | NB02 |
| ACF/PACF | ✅ | NB02, NB03 |
| Welch's t-test (Regime) | ✅ | NB02, NB03 |
| Mann-Whitney U | ✅ | NB02 |
| Levene (Variance equality) | ✅ | NB03 |
| STL Decomposition | ✅ | NB02, NB03 |
| Change-point (ruptures) | ❌ | Chưa có |
| RFM Analysis | ❌ | Chưa có |
| Cohort Analysis | ❌ | Chưa có |
| ABC Analysis (Product) | ❌ | Chưa có |
| Price Elasticity | ❌ | Chưa có |
| Kaplan-Meier (Churn) | ❌ | Chưa có |
| ANOVA (Category comparison) | ❌ | Chưa có |

> [!WARNING]
> **Gap chính:** EDA hiện tại quá tập trung vào Revenue time series (chiếm ~80% effort). Các dimension khác (Customer, Product, Geography) chỉ có 1-2 cells mô tả sơ bộ → **mất 10-15 điểm tiềm năng.**

---

### 3. Business Insight (15 điểm) — Hiện tại: ~6-8/15

| Tiêu chí | Trạng thái | Chi tiết |
|----------|------------|----------|
| Insights có số liệu cụ thể | ✅ Tốt | Revenue $5.0M → $3.0M, ACF=0.865, etc. |
| Cross-table insights | ⚠️ Yếu | Chủ yếu single-table analysis |
| Actionable recommendations | ❌ Thiếu | Insights toàn phục vụ model, không có business recommendation |
| Quantified impact | ❌ Thiếu | Không có "If X → expected Y% improvement" |
| Counter-intuitive findings | ⚠️ Có 1-2 | Customer ↑ nhưng Revenue ↓ (NB03 Insight 9) |

**Vấn đề lớn nhất:** Insights hiện tại hướng 100% vào feature engineering cho model, **không có business recommendations** cho BTC.

Ví dụ thiếu:
- "DOW effect: Wed revenue 1.092× vs Sat 0.911× → đề xuất dynamic pricing theo ngày"
- "Top 5% customers contribute X% revenue → recommend VIP program"
- "Stockout rate 67% nhưng fill rate 96% → investigate inventory classification"

---

### 4. Sáng Tạo & Kể Chuyện (5 điểm) — Hiện tại: ~1-2/5

| Tiêu chí | Trạng thái |
|----------|------------|
| Cross-dimensional narrative | ❌ Không có câu chuyện xuyên suốt |
| Unique visualizations | ❌ Chỉ dùng matplotlib cơ bản |
| CEO summary / Executive dashboard | ⚠️ Có 1 summary dashboard nhưng chưa executive-level |
| Animated/interactive elements | ❌ Không có |
| Storytelling flow | ⚠️ Mỗi notebook là isolated, không có narrative arc |

---

## 🎯 TỔNG ĐIỂM ƯỚC TÍNH

| Tiêu chí | Max | Hiện tại | Tiềm năng |
|----------|-----|----------|-----------|
| Visualization | 15 | **9-10** | 13-14 |
| Chiều sâu phân tích | 25 | **14-16** | 22-24 |
| Business Insight | 15 | **6-8** | 12-14 |
| Sáng tạo | 5 | **1-2** | 4-5 |
| **TỔNG** | **60** | **30-36** | **51-57** |

---

## 🚨 TOP 5 GAP QUAN TRỌNG NHẤT (ưu tiên fix)

### Gap 1: THIẾU RFM + Cohort Analysis ⭐⭐⭐⭐⭐
- **Mất:** ~6-8 điểm (Dimension 3: Customer Behavior)
- **Cần làm:** Notebook mới `eda_05_customer_rfm.ipynb`
  - RFM segmentation (3D scatter/treemap)
  - Cohort retention heatmap (signup_month × months_since)
  - Pareto 80/20 (top X% customers = Y% orders)
  - CLV by acquisition channel
  - Churn analysis

### Gap 2: THIẾU Geography & Logistics ⭐⭐⭐⭐
- **Mất:** ~5-7 điểm (Dimension 6)
- **Cần làm:** Section trong notebook mới `eda_06_geography.ipynb`
  - Choropleth map (revenue by region)
  - Delivery time vs return rate correlation
  - Ship mode analysis
  - Regional revenue growth comparison

### Gap 3: THIẾU Prescriptive Layer ⭐⭐⭐⭐⭐
- **Mất:** ~5-8 điểm (cả Business Insight lẫn Chiều sâu)
- **Cần làm:** Thêm section cuối mỗi dimension:
  - "Đề xuất: Dynamic pricing theo DOW (Wed premium, Sat discount) → +5-8% revenue"
  - "Đề xuất: VIP program cho top 5% customers → reduce churn X%"
  - "Đề xuất: Inventory buffer tháng 8 (CV=0.267) → giảm stockout risk"

### Gap 4: THIẾU Cross-Table Deep Joins ⭐⭐⭐⭐
- **Mất:** ~4-5 điểm
- **Hiện tại:** Hầu hết phân tích single-table
- **Cần làm:**
  - `orders → order_items → products → returns` pipeline
  - Revenue attribution by category over time
  - Return rate by product category
  - Promotion lift by category (join promotions → order_items)

### Gap 5: THIẾU Interactive + Advanced Viz ⭐⭐⭐
- **Mất:** ~3-4 điểm (Visualization + Sáng tạo)
- **Cần làm:**
  - 2-3 Plotly interactive charts (revenue timeline, correlation scatter)
  - Folium choropleth map
  - Sunburst/Treemap for product categories
  - Custom color palette xuyên suốt

---

## 📋 NHỮNG GÌ ĐÃ TỐT (Giữ nguyên)

> [!TIP]
> Các phần này đã đạt chất lượng tốt, không cần sửa nhiều:

1. ✅ **Revenue Time Series Analysis** — Rất sâu, có STL decomposition, ACF/PACF, regime detection
2. ✅ **Statistical Tests** — ADF, Welch's t-test, Mann-Whitney, Levene đều đúng và có kết luận rõ
3. ✅ **Structural Break 2019** — Phát hiện quan trọng, chứng minh bằng thống kê mạnh
4. ✅ **Feature Engineering Blueprint** — Kết nối EDA → model features tốt
5. ✅ **Training Window Audit** — Unique analysis, so sánh 3 windows rất hay
6. ✅ **10 Numbered Insights** trong NB03 — Format tốt, có số liệu

---

## 🛠️ KẾ HOẠCH HÀNH ĐỘNG (Ưu tiên theo ROI điểm)

### 🔴 Priority 0 — Tạo 1 notebook ALL-IN-ONE (4-6 giờ)

Tạo **`eda_05_comprehensive.ipynb`** bao gồm:

```
Section 1: Executive Summary (1 dashboard tổng hợp)
Section 2: Customer RFM + Cohort (3-4 charts + prescriptive)
Section 3: Product ABC + Returns Analysis (3-4 charts)  
Section 4: Geography + Logistics (choropleth + delivery analysis)
Section 5: Promotion Deep Dive (lift, halo, category-specific)
Section 6: Cross-Dimensional Insights (3+ joined analyses)
Section 7: Strategic Recommendations (table + quantified impact)
```

### 🟡 Priority 1 — Nâng cấp NB03 (2-3 giờ)

- Thêm Prescriptive section sau mỗi insight
- Đổi chart titles thành insight-driven
- Thêm custom color palette
- Thêm 2-3 Plotly charts

### 🟢 Priority 2 — Polish (1-2 giờ)

- Narrative flow giữa notebooks
- CEO executive summary page
- Color palette nhất quán
- Export figures DPI 150+

---

## ⚡ QUICK WIN — Insights "sẵn" chỉ cần code

Từ data đã có, đây là các insights **DỄ** phát hiện mà chưa có:

| Insight | Data Sources | Code Complexity | Điểm Impact |
|---------|-------------|-----------------|-------------|
| Customer Paradox: Customers ↑ but Revenue ↓ → lower AOV | customers + orders + sales | Low | ★★★★ |
| Return rate by category | returns + order_items + products | Low | ★★★ |
| Delivery time vs return correlation | shipments + returns | Low | ★★★ |
| Revenue by region (top 5 cities) | geography + orders | Low | ★★★ |
| Promotion ROI by discount type | promotions + order_items | Medium | ★★★★ |
| RFM segments (VIP/At-Risk/Lost) | customers + orders + payments | Medium | ★★★★★ |
| Cohort retention heatmap | customers + orders | Medium | ★★★★ |
| ABC product analysis | products + order_items | Medium | ★★★ |

---

> [!IMPORTANT]
> **Kết luận:** EDA hiện tại **mạnh về Revenue time series** nhưng **quá hẹp** — chỉ tập trung 1/6 dimensions. Để đạt 50+/60 điểm, cần mở rộng sang Customer, Product, Geography và thêm Prescriptive layer cho mọi insight. Effort ước tính: **6-8 giờ** nếu tập trung.
