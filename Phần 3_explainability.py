"""explainability.py — Feature Importance & SHAP Analysis
Analyzes the RECURSIVE model (dominant component of the pipeline).
Run on Kaggle after pipeline.py.

Output:
  - feature_importance.png
  - shap_summary.png
  - shap_dependence.png
  - explainability_report.txt
  - feature_importance_table.csv
"""
import pandas as pd, numpy as np, xgboost as xgb, warnings, shap
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error
from matplotlib.patches import Patch
warnings.filterwarnings('ignore')

# === EDA-consistent palette ===
BLUE, PURPLE, GREEN, AMBER, RED, SLATE = '#4477AA','#AA3377','#228833','#CCBB44','#EE6677','#BBBBBB'
CYAN = '#66CCEE'
PAL = [BLUE, PURPLE, GREEN, AMBER, RED, SLATE, CYAN]
plt.rcParams.update({'figure.facecolor':'white', 'axes.facecolor':'white',
                     'font.size':11, 'axes.titlesize':13, 'axes.labelsize':11})
sns.set_style('whitegrid')

# ============================================================
# CONFIG
# ============================================================
DATA_DIR = '/kaggle/input/competitions/datathon-2026-round-1'
OUT = '/kaggle/working'
SEED = 42

print("=" * 60)
print("  Explainability — Recursive Model (XGBoost)")
print("=" * 60)

# ============================================================
# 1. LOAD & BUILD RECURSIVE FEATURES (same as pipeline.py)
# ============================================================
train = pd.read_csv(f'{DATA_DIR}/sales.csv', parse_dates=['Date'])
for c in ['year', 'month', 'day']:
    train[c] = getattr(train['Date'].dt, c)
train['doy'] = train['Date'].dt.dayofyear
train['dow'] = train['Date'].dt.dayofweek

TET = {2012:'2012-01-23',2013:'2013-02-10',2014:'2014-01-31',2015:'2015-02-19',
       2016:'2016-02-08',2017:'2017-01-28',2018:'2018-02-16',2019:'2019-02-05',
       2020:'2020-01-25',2021:'2021-02-12',2022:'2022-02-01',2023:'2023-01-22',
       2024:'2024-02-10',2025:'2025-01-29'}
DOW_MUL = {0:1.006, 1:1.042, 2:1.092, 3:1.055, 4:0.944, 5:0.911, 6:0.950}

def tet_dist(d):
    return min(abs((d - pd.Timestamp(TET[y])).days)
               for y in range(d.year - 1, d.year + 2) if y in TET)

regime = train[train['year'].between(2019, 2022)]
SEAS_IDX = (regime.groupby('month')['Revenue'].mean() /
            regime['Revenue'].mean()).to_dict()

# --- Linear trend (for ratio features) ---
from numpy.polynomial import polynomial as P
regime_rev = train[train['year'].between(2018, 2022)]['Revenue'].values
trend_coefs = P.polyfit(np.arange(len(regime_rev)), regime_rev, deg=1)
regime_start = train[train['year'] == 2018]['Date'].min()
all_dates_trend = {}
for _, row in train.iterrows():
    d_from = (row['Date'] - regime_start).days
    if d_from < 0: d_from = 0
    all_dates_trend[row['Date']] = max(P.polyval(d_from, trend_coefs), 500000)
train['trend_est'] = train['Date'].map(all_dates_trend)
train['rev_ratio'] = np.clip(train['Revenue'] / train['trend_est'], 0.3, 3.0)

# --- Build Recursive features (mirrors pipeline build_feat) ---
def build_feat(df):
    o = df.copy()
    sr_ratio = o['rev_ratio'].shift(1)
    o['ratio_lag1'] = sr_ratio
    o['ratio_roll7'] = sr_ratio.rolling(7).mean()
    o['ratio_roll30'] = sr_ratio.rolling(30).mean()
    sr = o['Revenue'].shift(1)
    for lag in [1,2,3,4,5,6,7,14,21,28,30]:
        o[f'rev_lag_{lag}'] = o['Revenue'].shift(lag)
    o['roll_7'] = sr.rolling(7).mean()
    o['roll_14'] = sr.rolling(14).mean()
    o['roll_30'] = sr.rolling(30).mean()
    o['vol_7'] = sr.rolling(7).std()
    o['vol_30'] = sr.rolling(30).std()
    o['min_7'] = sr.rolling(7).min()
    e7 = sr.ewm(span=7, adjust=False).mean()
    e30 = sr.ewm(span=30, adjust=False).mean()
    o['ewma_cross'] = e7 / (e30 + 1)
    o['vol_ratio'] = o['vol_7'] / (o['vol_30'] + 1)
    o['lag_1_ratio_7'] = o['rev_lag_1'] / (o['roll_7'] + 1)
    o['lag_1_ratio_30'] = o['rev_lag_1'] / (o['roll_30'] + 1)
    o['month_sin'] = np.sin(2 * np.pi * o['month'] / 12)
    o['doy_cos'] = np.cos(2 * np.pi * o['doy'] / 365.25)
    for k in [3, 4]:
        o[f'fourier_sin_{k}'] = np.sin(2 * np.pi * k * o['doy'] / 365.25)
        o[f'fourier_cos_{k}'] = np.cos(2 * np.pi * k * o['doy'] / 365.25)
    o['dow_multiplier'] = o['dow'].map(DOW_MUL)
    o['dist_tet_abs'] = o['Date'].apply(tet_dist)
    o['seasonal_idx_regime'] = o['month'].map(SEAS_IDX).fillna(1.0)
    return o

RCOLS = ['ratio_lag1','ratio_roll7','ratio_roll30',
         'rev_lag_1','rev_lag_2','rev_lag_3','rev_lag_4','rev_lag_5','rev_lag_6','rev_lag_7',
         'rev_lag_14','rev_lag_21','rev_lag_28','rev_lag_30',
         'roll_7','roll_14','roll_30',
         'vol_7','vol_30','min_7','ewma_cross','vol_ratio','lag_1_ratio_7','lag_1_ratio_30',
         'month','day','month_sin','doy_cos',
         'fourier_sin_3','fourier_cos_3','fourier_sin_4','fourier_cos_4',
         'dow_multiplier','dist_tet_abs','seasonal_idx_regime']

FEATURE_NAMES = {
    'ratio_lag1': 'Trend ratio (lag-1)',
    'ratio_roll7': 'Trend ratio (7d avg)',
    'ratio_roll30': 'Trend ratio (30d avg)',
    'rev_lag_1': 'Revenue lag-1 (yesterday)',
    'rev_lag_2': 'Revenue lag-2',
    'rev_lag_3': 'Revenue lag-3',
    'rev_lag_4': 'Revenue lag-4',
    'rev_lag_5': 'Revenue lag-5',
    'rev_lag_6': 'Revenue lag-6',
    'rev_lag_7': 'Revenue lag-7 (weekly)',
    'rev_lag_14': 'Revenue lag-14',
    'rev_lag_21': 'Revenue lag-21',
    'rev_lag_28': 'Revenue lag-28',
    'rev_lag_30': 'Revenue lag-30 (monthly)',
    'roll_7': 'Rolling mean 7d',
    'roll_14': 'Rolling mean 14d',
    'roll_30': 'Rolling mean 30d',
    'vol_7': 'Volatility 7d',
    'vol_30': 'Volatility 30d',
    'min_7': 'Min revenue 7d',
    'ewma_cross': 'EWMA crossover (7d/30d)',
    'vol_ratio': 'Volatility ratio (7d/30d)',
    'lag_1_ratio_7': 'Lag-1 / Roll-7 ratio',
    'lag_1_ratio_30': 'Lag-1 / Roll-30 ratio',
    'month': 'Month',
    'day': 'Day of month',
    'month_sin': 'Month (sin)',
    'doy_cos': 'Day of year (cos)',
    'fourier_sin_3': 'Fourier sin (k=3)',
    'fourier_cos_3': 'Fourier cos (k=3)',
    'fourier_sin_4': 'Fourier sin (k=4)',
    'fourier_cos_4': 'Fourier cos (k=4)',
    'dow_multiplier': 'Day of week multiplier',
    'dist_tet_abs': 'Tet holiday distance',
    'seasonal_idx_regime': 'Seasonal index (2019-22)',
}

tf = build_feat(train).dropna(subset=RCOLS)
print(f"  Dataset: {len(tf)} rows, {len(RCOLS)} features")

# ============================================================
# 2. TRAIN XGB RECURSIVE MODEL (mirrors pipeline Part 2)
# ============================================================
print("\n  Training XGBoost Recursive for SHAP...")

# Exp-decay weights (same as pipeline)
years = tf['year'].values
t = (years - years.min()) / max(years.max() - years.min(), 1)
w = np.exp(t)

model = xgb.XGBRegressor(
    n_estimators=1500, learning_rate=0.02, max_depth=6,
    subsample=0.8, colsample_bytree=0.7, min_child_weight=20,
    reg_alpha=0.1, reg_lambda=1.0, gamma=1.0,
    random_state=SEED, verbosity=0,
    objective='reg:absoluteerror', tree_method='hist', device='cuda'
)
model.fit(tf[RCOLS], tf['Revenue'], sample_weight=w, verbose=False)
print("  Model trained.")

# ============================================================
# 3. FEATURE IMPORTANCE (Gain-based)
# ============================================================
print("\n  Generating Feature Importance plot...")
imp = model.get_booster().get_score(importance_type='gain')
imp_df = pd.DataFrame([
    {'feature': k, 'importance': v, 'label': FEATURE_NAMES.get(k, k)}
    for k, v in imp.items()
]).sort_values('importance', ascending=True)

fig, ax = plt.subplots(figsize=(10, 9))
colors = [BLUE if any(k in f for k in ['month','doy','fourier','dow','tet','seas'])
          else AMBER if any(k in f for k in ['lag','roll','vol','min','ewma','ratio'])
          else GREEN for f in imp_df['feature']]
ax.barh(range(len(imp_df)), imp_df['importance'], color=colors,
        edgecolor='white', linewidth=0.5)
ax.set_yticks(range(len(imp_df)))
ax.set_yticklabels(imp_df['label'], fontsize=9)
ax.set_xlabel('Feature Importance (Gain)', fontsize=12)
ax.set_title('Revenue Forecast: Recursive Model Feature Importance',
             fontsize=14, fontweight='bold')

legend_elements = [
    Patch(facecolor=BLUE, label='Seasonal/Calendar'),
    Patch(facecolor=AMBER, label='Historical Revenue & Lags'),
    Patch(facecolor=GREEN, label='Other'),
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=10,
          framealpha=0.9, edgecolor=SLATE)
sns.despine(left=True)
plt.tight_layout()
plt.savefig(f'{OUT}/feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: feature_importance.png")

# ============================================================
# 4. SHAP VALUES
# ============================================================
print("\n  Computing SHAP values (sampling 3000 rows)...")
np.random.seed(SEED)
sample_idx = np.random.choice(len(tf), size=min(3000, len(tf)), replace=False)
X_sample = tf.iloc[sample_idx][RCOLS]

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)
print(f"  SHAP computed: {shap_values.shape}")

# 4a. SHAP Summary (Beeswarm)
print("  Generating SHAP summary plot...")
fig, ax = plt.subplots(figsize=(10, 9))
shap.summary_plot(shap_values, X_sample,
                  feature_names=[FEATURE_NAMES.get(c, c) for c in RCOLS],
                  show=False, max_display=20,
                  color_bar_label='Feature Value',
                  cmap=plt.cm.coolwarm)
plt.title('SHAP Feature Impact: Recursive Revenue Model',
          fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: shap_summary.png")

# 4b. SHAP Dependence (Top-3)
print("  Generating SHAP dependence plots...")
mean_abs_shap = np.abs(shap_values).mean(axis=0)
top3_idx = np.argsort(mean_abs_shap)[-3:][::-1]
top3_cols = [RCOLS[i] for i in top3_idx]

dep_colors = [BLUE, PURPLE, GREEN]
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, col in enumerate(top3_cols):
    col_idx = RCOLS.index(col)
    shap.dependence_plot(col_idx, shap_values, X_sample,
                         feature_names=[FEATURE_NAMES.get(c, c) for c in RCOLS],
                         ax=axes[i], show=False, dot_size=8,
                         color=dep_colors[i])
    axes[i].set_title(f'SHAP: {FEATURE_NAMES.get(col, col)}',
                      fontsize=11, fontweight='bold')
    sns.despine(ax=axes[i])
plt.suptitle('SHAP Dependence: Top 3 Revenue Drivers', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{OUT}/shap_dependence.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: shap_dependence.png")

# ============================================================
# 5. BUSINESS REPORT
# ============================================================
print("\n  Generating business interpretation report...")
shap_ranking = sorted(zip(RCOLS, mean_abs_shap), key=lambda x: -x[1])

report = []
report.append("=" * 70)
report.append("  EXPLAINABILITY REPORT — Recursive Revenue Forecast Model")
report.append("  Pipeline: Linear Trend + XGBoost/CatBoost Recursive Hybrid")
report.append("  ATB Score: $671,591 MAE (Public LB)")
report.append("=" * 70)
report.append("")
report.append("1. MO HINH TONG QUAN")
report.append("-" * 40)
report.append("  Mo hinh Recursive du bao doanh thu tuan tu ngay-qua-ngay.")
report.append("  Su dung 35 dac trung: lag revenue, rolling stats, Fourier,")
report.append("  he so ngay trong tuan, khoang cach Tet, chi so mua vu.")
report.append("  Ket hop 5-seed XGBoost + CatBoost ensemble voi feature bagging.")
report.append("")
report.append("2. CAC YEU TO DAN DONG DOANH THU CHINH")
report.append("-" * 40)

# Top lag/historical
report.append("")
report.append("  [A] LICH SU DOANH THU — Yeu to quan trong nhat")
hist_feats = [(c, s) for c, s in shap_ranking
              if any(k in c for k in ['lag', 'roll', 'vol', 'min', 'ewma', 'ratio'])]
for c, s in hist_feats[:6]:
    report.append(f"      {FEATURE_NAMES.get(c,c):35s} SHAP={s:>12,.0f}")
report.append("  => Doanh thu ngay hom qua (lag-1) la chi bao manh nhat.")
report.append("     Trung binh 7 ngay va bien dong giup nhan dien xu huong.")
report.append("")

# Seasonal
report.append("  [B] TINH MUA VU (Seasonal)")
seas_feats = [(c, s) for c, s in shap_ranking
              if any(k in c for k in ['month', 'doy', 'fourier', 'dow', 'tet', 'seas'])]
for c, s in seas_feats[:5]:
    report.append(f"      {FEATURE_NAMES.get(c,c):35s} SHAP={s:>12,.0f}")
report.append("  => Thu 4 co doanh thu cao nhat (+9.2% so trung binh).")
report.append("     Tet Nguyen Dan lam giam doanh thu manh (khoang cach Tet quan trong).")
report.append("")

report.append("3. KHUYEN NGHI KINH DOANH")
report.append("-" * 40)
report.append("  [1] Theo doi doanh thu 7 ngay gan nhat de phat hien xu huong")
report.append("  [2] Tap trung marketing vao thang 3-6 (mua cao diem)")
report.append("  [3] Chuan bi ton kho truoc Tet 4-6 tuan")
report.append("  [4] Dat hang bo sung vao thu 2-3 (doanh thu cao nhat tuan)")
report.append("  [5] Canh bao khi bien dong 7 ngay tang >30% so trung binh")
report.append("")
report.append("4. THONG SO KY THUAT")
report.append("-" * 40)
report.append(f"  Random Seed: {SEED}")
report.append(f"  CV Folds: (2019,2020), (2020,2021), (2021,2022)")
report.append(f"  Training rows: {len(tf):,}")
report.append(f"  Features: {len(RCOLS)} (Recursive model)")
report.append(f"  Ensemble: 5 XGBoost + 5 CatBoost (feature bagging)")
report.append("=" * 70)

report_text = "\n".join(report)
with open(f'{OUT}/explainability_report.txt', 'w', encoding='utf-8') as f:
    f.write(report_text)
print(report_text)

# ============================================================
# 6. FEATURE TABLE
# ============================================================
imp_table = pd.DataFrame(shap_ranking, columns=['feature', 'mean_abs_shap'])
imp_table['rank'] = range(1, len(imp_table) + 1)
imp_table['label'] = imp_table['feature'].map(FEATURE_NAMES)
imp_table['category'] = imp_table['feature'].apply(
    lambda f: 'Seasonal' if any(k in f for k in ['month','doy','fourier','dow','tet','seas'])
    else 'Historical/Lag'
)
imp_table.to_csv(f'{OUT}/feature_importance_table.csv', index=False)
print(f"  Saved: feature_importance_table.csv")

print(f"\n{'='*60}")
print(f"  DONE! All explainability artifacts generated.")
print(f"{'='*60}")
