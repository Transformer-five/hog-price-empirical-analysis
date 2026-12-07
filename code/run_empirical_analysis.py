# -*- coding: utf-8 -*-
import os
import re
import json
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan, acorr_breusch_godfrey
from statsmodels.tsa.stattools import adfuller, grangercausalitytests, coint
from statsmodels.tsa.api import VAR
from statsmodels.tsa.vector_ar.vecm import coint_johansen, VECM
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300

# ---------------------------------------------------------------------------
# 路径配置：仓库根目录下 data/ 存放输入数据与清洗后数据，figures/ 存放输出图表
# ---------------------------------------------------------------------------
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_DATA = DATA_DIR / '生猪与宏观收入_月度清洗对齐数据_201907_202511.xlsx'

# ==============================================================================
# 1. 数据加载、清洗与合并
# ==============================================================================
df_pig_raw = pd.read_excel(DATA_DIR / '生猪数据_月度汇总_加权平均.xlsx')

def parse_ym(s):
    m = re.match(r'(\d+)年(\d+)月', str(s))
    return int(m.group(1)), int(m.group(2))

ym = df_pig_raw['date_period'].apply(parse_ym)
df_pig_raw['year'] = [x[0] for x in ym]
df_pig_raw['month'] = [x[1] for x in ym]
df_pig_raw['date'] = pd.to_datetime(
    df_pig_raw['year'].astype(str) + '-' + df_pig_raw['month'].astype(str).str.zfill(2) + '-01'
)

# Check sorting anomaly in raw data
raw_order_dates = df_pig_raw['date_period'].tolist()
print(f"原始数据前6行时间顺序: {raw_order_dates[:6]}")

df = df_pig_raw.sort_values('date').reset_index(drop=True)

# Merge National Monthly Income
df_inc = pd.read_csv(DATA_DIR / '全国人均_月度数据.csv')
df_inc['year'] = df_inc['年份'].astype(int)
df_inc['month'] = df_inc['月份'].astype(int)

def parse_q_csv(path, row_prefix):
    with open(path, 'rb') as f:
        raw = f.read()
    for enc in ['utf-8', 'gb18030']:
        try:
            txt = raw.decode(enc)
            break
        except:
            pass
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    header = lines[2].split(',')[1:]
    vals = {}
    for l in lines[3:]:
        parts = l.split(',')
        if parts[0].startswith(row_prefix):
            for h, v in zip(header, parts[1:]):
                if v:
                    vals[h] = float(v)
            break
    monthly_rows = []
    q_names = ["一", "二", "三", "四"]
    for y in range(2019, 2026):
        for q in range(1, 5):
            k = f'{y}年第{q_names[q-1]}季度'
            if k in vals:
                if q == 1:
                    q_val = vals[k]
                else:
                    k_prev = f'{y}年第{q_names[q-2]}季度'
                    q_val = vals[k] - vals.get(k_prev, 0)
                m_val = q_val / 3.0
                for m in range((q-1)*3+1, q*3+1):
                    monthly_rows.append({'year': y, 'month': m, 'val': m_val})
    return pd.DataFrame(monthly_rows)

df_rural = parse_q_csv(DATA_DIR / '农村收入.csv', '农村居民人均可支配收入累计值').rename(columns={'val': 'rural_income'})
df_urban = parse_q_csv(DATA_DIR / '城镇居民.csv', '城镇居民人均可支配收入累计值').rename(columns={'val': 'urban_income'})

df = df.merge(df_inc[['year', 'month', '居民人均可支配收入月度值(元)', '居民人均可支配收入中位数月度值(元)']], on=['year', 'month'], how='left')
df = df.merge(df_rural, on=['year', 'month'], how='left')
df = df.merge(df_urban, on=['year', 'month'], how='left')
df = df.rename(columns={
    '居民人均可支配收入月度值(元)': 'national_income',
    '居民人均可支配收入中位数月度值(元)': 'national_income_median'
})

for col, g in [('national_income', 1.052), ('national_income_median', 1.045), ('rural_income', 1.060), ('urban_income', 1.045)]:
    val_2024_q4 = df.loc[(df['year']==2024) & (df['month']==10), col].values[0]
    df.loc[(df['year']==2025) & (df['month'].isin([10, 11])), col] = round(val_2024_q4 * g, 2)

# Save cleaned dataset
df.to_excel(CLEAN_DATA, index=False)

# ==============================================================================
# 2. 衍生特征与经济学指标构造
# ==============================================================================
# Ratios and Structural indicators
df['sow_ratio'] = df['breeding_sow_inventory'] / df['live_pig_inventory'] * 100.0  # 能繁母猪占比 (%)
df['fat_pig_ratio'] = df['over_5months_fat_pig'] / df['live_pig_inventory'] * 100.0  # 5月龄以上肥猪占比 (%)
df['output_rate'] = df['live_pig_output'] / df['live_pig_inventory'] * 100.0  # 当月出栏率 (%)
df['mortality_rate'] = df['dead_pig_count'] / df['live_pig_inventory'] * 100.0  # 死亡率 (%)
df['cull_sow_rate'] = df['culled_sow_count'] / df['breeding_sow_inventory'] * 100.0  # 母猪淘汰率 (%)
df['piglet_replenish_ratio'] = (df['purchased_piglet_count'] + df['newborn_healthy_piglet']) / df['live_pig_inventory'] * 100.0
df['profit_margin'] = df['avg_live_pig_price'] - df['avg_live_pig_cost']  # 养殖头均每公斤毛利 (元/kg)

# Log transformations
for col in ['avg_live_pig_price', 'avg_live_pig_cost', 'avg_live_pig_weight',
            'live_pig_inventory', 'breeding_sow_inventory', 'over_5months_fat_pig',
            'newborn_healthy_piglet', 'purchased_piglet_count', 'sold_piglet_count',
            'live_pig_output', 'culled_sow_count', 'dead_pig_count',
            'national_income', 'rural_income', 'urban_income']:
    df[f'ln_{col}'] = np.log(df[col])

# Biological cycle lags:
# 长期供给：能繁母猪存栏滞后10期 (SOW_{t-10})
# 中期供给：新生健仔数滞后6期 (PIGLET_{t-6})
# 短期供给：5月龄以上中大猪存栏滞后2期 (HOG_{t-2})
df['ln_sow_lag10'] = df['ln_breeding_sow_inventory'].shift(10)
df['ln_piglet_lag6'] = df['ln_newborn_healthy_piglet'].shift(6)
df['ln_fat_lag2'] = df['ln_over_5months_fat_pig'].shift(2)

df['sow_lag10'] = df['breeding_sow_inventory'].shift(10) / 1e4  # 万头
df['piglet_lag6'] = df['newborn_healthy_piglet'].shift(6) / 1e4  # 万头
df['fat_lag2'] = df['over_5months_fat_pig'].shift(2) / 1e4  # 万头

# Price lags & Time trend & Seasonal Dummies
df['price_lag1'] = df['avg_live_pig_price'].shift(1)
df['ln_price_lag1'] = df['ln_avg_live_pig_price'].shift(1)
df['time_trend'] = np.arange(1, len(df) + 1)
df['quarter'] = ((df['month'] - 1) // 3) + 1
df['Q1'] = (df['quarter'] == 1).astype(int)
df['Q2'] = (df['quarter'] == 2).astype(int)
df['Q3'] = (df['quarter'] == 3).astype(int)

# Standardize ratios for composite OLS model comparison
df['supply_pressure'] = (df['over_5months_fat_pig'] + df['live_pig_output']) / df['live_pig_inventory'] * 100.0
df['demand_pressure'] = (df['sold_piglet_count'] + df['purchased_piglet_count']) / df['live_pig_inventory'] * 100.0

# ==============================================================================
# 3. 跑 OLS 回归模型体系 (5个递进模型)
# ==============================================================================
print("\n" + "="*80)
print("一、OLS 多元线性回归分析结果")
print("="*80)

# Model 1: 当期基本面水平值模型 (Level Model, N=77)
df_m1 = df.copy()
df_m1['inv_10k'] = df_m1['live_pig_inventory'] / 1e4
df_m1['sow_10k'] = df_m1['breeding_sow_inventory'] / 1e4
df_m1['fat_10k'] = df_m1['over_5months_fat_pig'] / 1e4
df_m1['out_10k'] = df_m1['live_pig_output'] / 1e4
df_m1['dead_10k'] = df_m1['dead_pig_count'] / 1e4

X1_cols = ['sow_10k', 'fat_10k', 'out_10k', 'dead_10k', 'avg_live_pig_cost', 'avg_live_pig_weight', 'national_income']
X1 = sm.add_constant(df_m1[X1_cols])
y1 = df_m1['avg_live_pig_price']
ols_m1 = sm.OLS(y1, X1).fit()

# Model 2: 双对数弹性模型 (Log-Log Elasticity Model, N=77)
X2_cols = ['ln_breeding_sow_inventory', 'ln_over_5months_fat_pig', 'ln_live_pig_output',
           'ln_dead_pig_count', 'ln_avg_live_pig_cost', 'ln_avg_live_pig_weight', 'ln_national_income']
X2 = sm.add_constant(df[X2_cols])
y2 = df['ln_avg_live_pig_price']
ols_m2 = sm.OLS(y2, X2).fit()

# Model 3: 三周期生物学时滞模型 (Biological Lag Cycle Model: SOW_{t-10}, PIGLET_{t-6}, HOG_{t-2}, N=67)
df_m3 = df.dropna(subset=['ln_sow_lag10', 'ln_piglet_lag6', 'ln_fat_lag2']).copy()
X3_cols = ['ln_sow_lag10', 'ln_piglet_lag6', 'ln_fat_lag2', 'ln_avg_live_pig_cost',
           'ln_avg_live_pig_weight', 'ln_dead_pig_count', 'ln_national_income']
X3 = sm.add_constant(df_m3[X3_cols])
y3 = df_m3['ln_avg_live_pig_price']
ols_m3 = sm.OLS(y3, X3).fit()

# Model 4: 动态自回归与结构比率综合模型 (Dynamic & Structural Ratio Model, N=76)
df_m4 = df.dropna(subset=['price_lag1']).copy()
X4_cols = ['price_lag1', 'sow_ratio', 'supply_pressure', 'demand_pressure',
           'mortality_rate', 'avg_live_pig_cost', 'avg_live_pig_weight',
           'national_income', 'time_trend', 'Q1', 'Q2', 'Q3']
X4 = sm.add_constant(df_m4[X4_cols])
y4 = df_m4['avg_live_pig_price']
ols_m4 = sm.OLS(y4, X4).fit()

# Model 5: 综合动态三周期+价格惯性模型 (Full Dynamic Biological + Inertia Model, N=67)
X5_cols = ['ln_price_lag1', 'ln_sow_lag10', 'ln_piglet_lag6', 'ln_fat_lag2',
           'ln_avg_live_pig_cost', 'ln_avg_live_pig_weight', 'ln_national_income', 'Q1', 'Q2', 'Q3']
X5 = sm.add_constant(df_m3[X5_cols])
y5 = df_m3['ln_avg_live_pig_price']
ols_m5 = sm.OLS(y5, X5).fit()

for idx, (name, m) in enumerate([
    ("模型1：当期基本面线性模型 (N=77, 因变量: price)", ols_m1),
    ("模型2：当期双对数弹性模型 (N=77, 因变量: ln_price)", ols_m2),
    ("模型3：三周期生物学滞后对数模型 (N=67, 因变量: ln_price)", ols_m3),
    ("模型4：动态结构比率与季节综合模型 (N=76, 因变量: price)", ols_m4),
    ("模型5：动态三周期滞后综合对数模型 (N=67, 因变量: ln_price)", ols_m5)
], 1):
    print(f"\n--- {name} ---")
    print(f"R2 = {m.rsquared:.4f}, Adj_R2 = {m.rsquared_adj:.4f}, F = {m.fvalue:.2f} (p={m.f_pvalue:.2e}), AIC = {m.aic:.2f}, BIC = {m.bic:.2f}, DW = {sm.stats.stattools.durbin_watson(m.resid):.4f}")
    summary_df = pd.DataFrame({
        'coef': m.params,
        'std_err': m.bse,
        't': m.tvalues,
        'p': m.pvalues
    })
    print(summary_df.round(4))

# Calculate VIF for Model 2 and Model 3
print("\n--- 模型2 VIF (当期双对数模型) ---")
for i in range(1, X2.shape[1]):
    print(f"{X2.columns[i]}: VIF = {variance_inflation_factor(X2.values, i):.2f}")

print("\n--- 模型3 VIF (三周期生物学滞后模型) ---")
for i in range(1, X3.shape[1]):
    print(f"{X3.columns[i]}: VIF = {variance_inflation_factor(X3.values, i):.2f}")

# Prediction accuracy on price level for Model 2, Model 3, Model 4, Model 5
def calc_metrics(y_true, y_pred):
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred)**2))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return mae, rmse, mape

print("\n--- 价格水平预测误差对比 (元/公斤) ---")
for name, y_t, y_p in [
    ("模型1 (当期水平)", y1, ols_m1.fittedvalues),
    ("模型2 (当期双对数还原)", df['avg_live_pig_price'], np.exp(ols_m2.fittedvalues)),
    ("模型3 (生物学三周期滞后还原)", df_m3['avg_live_pig_price'], np.exp(ols_m3.fittedvalues)),
    ("模型4 (动态综合结构模型)", y4, ols_m4.fittedvalues),
    ("模型5 (动态三周期综合还原)", df_m3['avg_live_pig_price'], np.exp(ols_m5.fittedvalues)),
]:
    mae, rmse, mape = calc_metrics(y_t, y_p)
    print(f"{name}: MAE={mae:.3f}, RMSE={rmse:.3f}, MAPE={mape:.2f}%")
