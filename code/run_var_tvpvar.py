# -*- coding: utf-8 -*-
import os
import re
import json
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from statsmodels.tsa.api import VAR
from statsmodels.tsa.vector_ar.vecm import coint_johansen, VECM
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300

# ---------------------------------------------------------------------------
# 路径配置：仓库根目录下 data/ 存放输入数据，figures/ 存放输出图表
# ---------------------------------------------------------------------------
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "figures"

df = pd.read_excel(DATA_DIR / '生猪与宏观收入_月度清洗对齐数据_201907_202511.xlsx')

for col in ['avg_live_pig_price', 'avg_live_pig_cost', 'avg_live_pig_weight',
            'live_pig_inventory', 'breeding_sow_inventory', 'over_5months_fat_pig',
            'newborn_healthy_piglet', 'purchased_piglet_count', 'sold_piglet_count',
            'live_pig_output', 'culled_sow_count', 'dead_pig_count',
            'national_income', 'rural_income', 'urban_income']:
    df[f'ln_{col}'] = np.log(df[col])

df['ln_sow_lag10'] = df['ln_breeding_sow_inventory'].shift(10)
df['ln_piglet_lag6'] = df['ln_newborn_healthy_piglet'].shift(6)
df['ln_fat_lag2'] = df['ln_over_5months_fat_pig'].shift(2)

# ==============================================================================
# 1. ADF 平稳性检验 (原序列与一阶差分)
# ==============================================================================
print("="*80)
print("二、ADF 单位根平稳性检验")
print("="*80)

test_vars = [
    ('ln_avg_live_pig_price', '生猪价格对数(ln_PIGP)'),
    ('ln_breeding_sow_inventory', '能繁母猪存栏对数(ln_SOW)'),
    ('ln_newborn_healthy_piglet', '新生健仔数对数(ln_PIGLET)'),
    ('ln_over_5months_fat_pig', '5月龄以上中大猪对数(ln_HOG)'),
    ('ln_live_pig_output', '生猪出栏量对数(ln_OUTPUT)'),
    ('ln_avg_live_pig_cost', '养殖成本对数(ln_COST)'),
    ('ln_avg_live_pig_weight', '出栏均重对数(ln_WEIGHT)'),
    ('ln_dead_pig_count', '病死猪数对数(ln_DEAD)'),
    ('ln_national_income', '居民人均可支配收入对数(ln_INCOME)')
]

adf_rows = []
for col, label in test_vars:
    s = df[col].dropna()
    ds = s.diff().dropna()
    res_lvl = adfuller(s, autolag='AIC')
    res_diff = adfuller(ds, autolag='AIC')
    adf_rows.append({
        '变量': label,
        '原序列ADF': round(res_lvl[0], 4),
        '原序列p值': round(res_lvl[1], 4),
        '原序列结论': '平稳I(0)' if res_lvl[1] < 0.05 else '非平稳',
        '一阶差分ADF': round(res_diff[0], 4),
        '一阶差分p值': round(res_diff[1], 4),
        '一阶差分结论': '平稳I(1)' if res_diff[1] < 0.05 else '非平稳'
    })
df_adf = pd.DataFrame(adf_rows)
print(df_adf.to_string(index=False))

# ==============================================================================
# 2. VAR 模型系统 A：核心五变量全产业链系统 (N=77, 2019M7-2025M11)
#    [ln_avg_live_pig_price, ln_breeding_sow_inventory, ln_over_5months_fat_pig, ln_avg_live_pig_cost, ln_national_income]
#    以及 VAR 模型系统 B：三周期生物学时滞系统 (N=67, 2020M5-2025M11)
#    [ln_avg_live_pig_price, ln_sow_lag10, ln_piglet_lag6, ln_fat_lag2, ln_avg_live_pig_cost, ln_national_income]
# ==============================================================================
print("\n" + "="*80)
print("三、VAR 模型滞后阶数选择与估计")
print("="*80)

var_cols_A = ['ln_avg_live_pig_price', 'ln_breeding_sow_inventory', 'ln_over_5months_fat_pig', 'ln_avg_live_pig_cost', 'ln_national_income']
var_data_A = df[var_cols_A].copy()
var_data_A.index = df['date']

model_var_A = VAR(var_data_A)
lag_order_A = model_var_A.select_order(maxlags=6)
print("\n--- 系统A (当期五变量系统) 滞后阶数选择准则 ---")
print(lag_order_A.summary())

res_var_A2 = model_var_A.fit(2)
print("\n--- 系统A VAR(2) 特征根模长 (是否全部 < 1 / 对应倒数在单位圆内) ---")
roots_A2 = np.abs(res_var_A2.roots)
print("Roots moduli (should be > 1 in statsmodels convention):", np.round(roots_A2, 4))
print("Inverse roots moduli (should be < 1):", np.round(1.0 / roots_A2, 4))
print("Is stable:", res_var_A2.is_stable())

# Check System B (Three Biological Cycle Lags + Cost + Income)
var_cols_B = ['ln_avg_live_pig_price', 'ln_sow_lag10', 'ln_piglet_lag6', 'ln_fat_lag2', 'ln_avg_live_pig_cost', 'ln_national_income']
var_data_B = df[var_cols_B].dropna().copy()
var_data_B.index = df.loc[var_data_B.index, 'date']

model_var_B = VAR(var_data_B)
lag_order_B = model_var_B.select_order(maxlags=5)
print("\n--- 系统B (三周期滞后六变量系统) 滞后阶数选择准则 ---")
print(lag_order_B.summary())

res_var_B2 = model_var_B.fit(2)
roots_B2 = np.abs(res_var_B2.roots)
print("System B Inverse roots moduli (< 1):", np.round(1.0 / roots_B2, 4))
print("System B Is stable:", res_var_B2.is_stable())

# ==============================================================================
# 3. 格兰杰因果检验 (Granger Causality Tests)
# ==============================================================================
print("\n" + "="*80)
print("四、格兰杰因果关系检验 (对生猪价格 ln_avg_live_pig_price)")
print("="*80)

gc_candidates = [
    ('ln_breeding_sow_inventory', '能繁母猪存栏(ln_SOW)'),
    ('ln_sow_lag10', '能繁母猪存栏滞后10期(ln_SOW_t-10)'),
    ('ln_newborn_healthy_piglet', '新生健仔数(ln_PIGLET)'),
    ('ln_piglet_lag6', '新生健仔数滞后6期(ln_PIGLET_t-6)'),
    ('ln_over_5months_fat_pig', '5月龄以上中大猪(ln_HOG)'),
    ('ln_fat_lag2', '5月龄以上中大猪滞后2期(ln_HOG_t-2)'),
    ('ln_live_pig_output', '生猪出栏量(ln_OUTPUT)'),
    ('ln_avg_live_pig_cost', '生猪养殖成本(ln_COST)'),
    ('ln_avg_live_pig_weight', '生猪出栏均重(ln_WEIGHT)'),
    ('ln_dead_pig_count', '生猪死亡数(ln_DEAD)'),
    ('ln_national_income', '居民人均可支配收入(ln_INCOME)')
]

for col, label in gc_candidates:
    sub = df[['ln_avg_live_pig_price', col]].dropna()
    res_gc = grangercausalitytests(sub[['ln_avg_live_pig_price', col]], maxlag=4, verbose=False)
    res_rev = grangercausalitytests(sub[[col, 'ln_avg_live_pig_price']], maxlag=4, verbose=False)
    p_vals = [round(res_gc[k][0]['ssr_ftest'][1], 4) for k in range(1, 5)]
    f_vals = [round(res_gc[k][0]['ssr_ftest'][0], 2) for k in range(1, 5)]
    p_rev = [round(res_rev[k][0]['ssr_ftest'][1], 4) for k in range(1, 5)]
    best_lag = np.argmin(p_vals) + 1
    best_rev_lag = np.argmin(p_rev) + 1
    print(f"{label:32s} -> 猪价: 最优滞后={best_lag}阶, F={f_vals[best_lag-1]:6.2f}, p={p_vals[best_lag-1]:.4f} | 猪价 -> 该变量: 最优滞后={best_rev_lag}阶, p={p_rev[best_rev_lag-1]:.4f}")

# ==============================================================================
# 4. 脉冲响应 (IRF) 与预测误差方差分解 (FEVD)
# ==============================================================================
print("\n" + "="*80)
print("五、脉冲响应 (IRF) 与方差分解 (FEVD) 结果")
print("="*80)

# Reorder variables in Cholesky order (most exogenous to most endogenous):
# Order: [ln_national_income, ln_avg_live_pig_cost, ln_breeding_sow_inventory, ln_over_5months_fat_pig, ln_avg_live_pig_price]
chol_A = ['ln_national_income', 'ln_avg_live_pig_cost', 'ln_breeding_sow_inventory', 'ln_over_5months_fat_pig', 'ln_avg_live_pig_price']
var_chol_A = VAR(var_data_A[chol_A]).fit(2)
irf_A = var_chol_A.irf(15)
fevd_A = var_chol_A.fevd(15)

# Print IRF of Pig Price (index 4) to 1 std shock in each variable
print("\n--- 系统A (Cholesky正交化脉冲响应): 各变量1标准差冲击对 ln_PIGP 的动态响应 ---")
irf_price_A = pd.DataFrame(irf_A.orth_irfs[:, 4, :], columns=chol_A)
irf_price_A.index.name = 'Horizon'
print(irf_price_A.loc[[0, 1, 2, 3, 6, 9, 12, 15]].round(4))

print("\n--- 系统A: 生猪价格预测误差方差分解 (FEVD, %) ---")
# In statsmodels FEVD, decomp[var_idx] has shape (periods, n_vars)
price_idx_A = chol_A.index('ln_avg_live_pig_price')
fevd_price_A = pd.DataFrame(fevd_A.decomp[price_idx_A] * 100, columns=chol_A)
fevd_price_A.index = range(1, 16)
print(fevd_price_A.loc[[1, 2, 3, 6, 9, 12, 15]].round(2))

# Also for System B (Biological lag system):
chol_B = ['ln_national_income', 'ln_avg_live_pig_cost', 'ln_sow_lag10', 'ln_piglet_lag6', 'ln_fat_lag2', 'ln_avg_live_pig_price']
var_chol_B = VAR(var_data_B[chol_B]).fit(2)
irf_B = var_chol_B.irf(15)
fevd_B = var_chol_B.fevd(15)

print("\n--- 系统B (三周期滞后系统 Cholesky正交化脉冲响应): 各变量1标准差冲击对 ln_PIGP 的动态响应 ---")
irf_price_B = pd.DataFrame(irf_B.orth_irfs[:, 5, :], columns=chol_B)
print(irf_price_B.loc[[0, 1, 2, 3, 6, 9, 12, 15]].round(4))

print("\n--- 系统B: 生猪价格预测误差方差分解 (FEVD, %) ---")
price_idx_B = chol_B.index('ln_avg_live_pig_price')
fevd_price_B = pd.DataFrame(fevd_B.decomp[price_idx_B] * 100, columns=chol_B)
fevd_price_B.index = range(1, 16)
print(fevd_price_B.loc[[1, 2, 3, 6, 9, 12, 15]].round(2))

# ==============================================================================
# 5. Johansen 协整检验与 VECM 向量误差修正模型
# ==============================================================================
print("\n" + "="*80)
print("六、Johansen 协整检验与 VECM 向量误差修正模型")
print("="*80)

joh_A = coint_johansen(var_data_A[chol_A], det_order=0, k_ar_diff=1)
print("--- 系统A Johansen 迹检验 (Trace Statistic) 与最大特征值检验 ---")
for r in range(len(chol_A)):
    print(f"r <= {r}: Trace Stat = {joh_A.lr1[r]:7.2f} (5% CV = {joh_A.cvt[r, 1]:6.2f}), Max-Eigen Stat = {joh_A.lr2[r]:7.2f} (5% CV = {joh_A.cvm[r, 1]:6.2f})")

vecm_order = ['ln_avg_live_pig_price', 'ln_breeding_sow_inventory', 'ln_over_5months_fat_pig', 'ln_avg_live_pig_cost', 'ln_national_income']
vecm_A = VECM(var_data_A[vecm_order], k_ar_diff=1, coint_rank=1, deterministic='co').fit()
print("\n--- VECM 长期协整向量 beta (标准化于 ln_avg_live_pig_price = 1) ---")
for col, b in zip(vecm_order, vecm_A.beta[:, 0]):
    print(f"  {col:30s}: {b:8.4f}")
print("\n--- VECM 误差修正系数 alpha (短期向长期均衡调整速度) ---")
for col, a, pval in zip(vecm_order, vecm_A.alpha[:, 0], vecm_A.pvalues_alpha[:, 0]):
    print(f"  d({col:28s}): alpha = {a:8.4f} (p = {pval:.4f})")

# ==============================================================================
# 6. TVP-VAR 时变参数向量自回归模型 (卡尔曼滤波状态空间估计 / 滚动时变脉冲响应)
# ==============================================================================
print("\n" + "="*80)
print("七、TVP-VAR 时变参数模型估计与关键历史时点脉冲响应对比")
print("="*80)

# Implement Kalman Filter TVP-VAR(1) with Stochastic Volatility (EWMA covariance) on real data
# Variables: [ln_avg_live_pig_price, ln_breeding_sow_inventory, ln_over_5months_fat_pig, ln_avg_live_pig_cost, ln_national_income]
tvp_cols = ['ln_avg_live_pig_price', 'ln_breeding_sow_inventory', 'ln_over_5months_fat_pig', 'ln_avg_live_pig_cost', 'ln_national_income']
Y_tvp = var_data_A[tvp_cols].values
dates_tvp = var_data_A.index
T_tvp, K_tvp = Y_tvp.shape

# Standardize first differences or demeaned levels for stable Kalman filter state space TVP-VAR(1)
# In TVP-VAR literature (Primiceri 2005; Nakajima 2011), TVP-VAR is estimated with forgetting factor / Kalman filter (Koop & Korobilis 2013, 2014)
# Let's implement Koop & Korobilis (2013) Forgetting Factor TVP-VAR with EWMA time-varying volatility (lambda=0.96, kappa=0.94)!
def estimate_tvp_var_kk(Y, p=1, lam=0.96, kappa=0.94):
    """
    Koop & Korobilis (2013) TVP-VAR with forgetting factor (Kalman Filter + EWMA Stochastic Volatility)
    Exact analytical Bayesian state-space filter for time-varying parameters and time-varying covariance matrix.
    """
    T, K = Y.shape
    m = K * p + 1  # number of regressors per equation (intercept + K*p lags)
    
    # Construct X and Y_eff
    X_list = []
    Y_eff = Y[p:]
    for t in range(p, T):
        x_t = [1.0]
        for lag in range(1, p + 1):
            x_t.extend(Y[t - lag])
        X_list.append(x_t)
    X_mat = np.array(X_list)  # (T_eff, m)
    T_eff = len(Y_eff)
    
    # Initialize using OLS on first 24 observations (training sample)
    init_n = min(24, T_eff // 2)
    X_init = X_mat[:init_n]
    Y_init = Y_eff[:init_n]
    B_ols = np.linalg.lstsq(X_init, Y_init, rcond=None)[0]  # (m, K)
    res_init = Y_init - X_init @ B_ols
    Sigma_0 = (res_init.T @ res_init) / max(1, (init_n - m))
    
    # Equation-by-equation state vector beta_t of size (m, K)
    beta_tt = B_ols.copy()
    P_tt = np.repeat((np.linalg.pinv(X_init.T @ X_init + 0.1 * np.eye(m)))[:, :, None], K, axis=2) * 0.5
    Sigma_t = Sigma_0.copy()
    
    beta_store = np.zeros((T_eff, K, m))  # [t, eq, param]
    sigma_store = np.zeros((T_eff, K, K))
    
    for t in range(T_eff):
        x_t = X_mat[t]  # (m,)
        y_t = Y_eff[t]  # (K,)
        
        # Prediction step with forgetting factor lam
        beta_pred = beta_tt.copy()
        P_pred = P_tt / lam
        
        # Forecast error
        y_hat = x_t @ beta_pred  # (K,)
        e_t = y_t - y_hat  # (K,)
        
        # Update EWMA covariance matrix Sigma_t (Stochastic Volatility)
        if t > 0:
            Sigma_t = kappa * Sigma_t + (1 - kappa) * np.outer(e_t, e_t)
        
        # Kalman gain and update for each equation i
        for i in range(K):
            R_i = Sigma_t[i, i]
            P_i = P_pred[:, :, i]
            f_i = float(x_t @ P_i @ x_t.T + R_i)
            K_gain = (P_i @ x_t) / f_i  # (m,)
            beta_tt[:, i] = beta_pred[:, i] + K_gain * e_t[i]
            P_tt[:, :, i] = P_i - np.outer(K_gain, x_t) @ P_i
            
        beta_store[t] = beta_tt.T
        sigma_store[t] = Sigma_t.copy()
        
    return beta_store, sigma_store, dates_tvp[p:]

beta_tvp, sigma_tvp, tvp_dates = estimate_tvp_var_kk(Y_tvp, p=1, lam=0.95, kappa=0.94)

# Summarize time-varying parameters across three sub-periods:
# Period 1: 非洲猪瘟高价复产期 (2019M8 - 2021M5)
# Period 2: 产能集中释放与周期二次寻底期 (2021M6 - 2023M12)
# Period 3: 产能去化与绿色高质微利均衡期 (2024M1 - 2025M11)
tvp_df = pd.DataFrame({
    'date': tvp_dates,
    'b_price_lag1': beta_tvp[:, 0, 1],
    'b_sow_to_price': beta_tvp[:, 0, 2],
    'b_fat_to_price': beta_tvp[:, 0, 3],
    'b_cost_to_price': beta_tvp[:, 0, 4],
    'b_inc_to_price': beta_tvp[:, 0, 5],
    'vol_price': np.sqrt(sigma_tvp[:, 0, 0])
})

p1_mask = tvp_df['date'] <= '2021-05-01'
p2_mask = (tvp_df['date'] >= '2021-06-01') & (tvp_df['date'] <= '2023-12-01')
p3_mask = tvp_df['date'] >= '2024-01-01'

print("\n--- TVP-VAR 时变参数与随机波动率在三个历史阶段均值对比 ---")
for label, mask in [
    ("阶段一：非瘟后高价与产能恢复期 (2019.08-2021.05)", p1_mask),
    ("阶段二：产能过剩与周期二次波动期 (2021.06-2023.12)", p2_mask),
    ("阶段三：产能理性优化与微利平衡期 (2024.01-2025.11)", p3_mask)
]:
    sub = tvp_df[mask]
    print(f"\n{label} (样本数={len(sub)}):")
    for col, cname in [
        ('b_price_lag1', '价格自身惯性系数(PIGP_t-1 -> PIGP_t)'),
        ('b_sow_to_price', '母猪存栏弹性系数(SOW_t-1 -> PIGP_t)'),
        ('b_fat_to_price', '中大猪存栏弹性系数(HOG_t-1 -> PIGP_t)'),
        ('b_cost_to_price', '养殖成本传导系数(COST_t-1 -> PIGP_t)'),
        ('b_inc_to_price', '居民收入拉动系数(INC_t-1 -> PIGP_t)'),
        ('vol_price', '生猪价格随机波动率(SV_PIGP)')
    ]:
        print(f"  {cname:42s}: 均值 = {sub[col].mean():8.4f}, 标准差 = {sub[col].std():8.4f}")
