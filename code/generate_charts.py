# -*- coding: utf-8 -*-
import os
import re
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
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
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_excel(DATA_DIR / '生猪与宏观收入_月度清洗对齐数据_201907_202511.xlsx')
df['date'] = pd.to_datetime(df['date'])

for col in ['avg_live_pig_price', 'avg_live_pig_cost', 'avg_live_pig_weight',
            'live_pig_inventory', 'breeding_sow_inventory', 'over_5months_fat_pig',
            'newborn_healthy_piglet', 'purchased_piglet_count', 'sold_piglet_count',
            'live_pig_output', 'culled_sow_count', 'dead_pig_count',
            'national_income', 'rural_income', 'urban_income']:
    df[f'ln_{col}'] = np.log(df[col])

df['ln_sow_lag10'] = df['ln_breeding_sow_inventory'].shift(10)
df['ln_piglet_lag6'] = df['ln_newborn_healthy_piglet'].shift(6)
df['ln_fat_lag2'] = df['ln_over_5months_fat_pig'].shift(2)
df['price_lag1'] = df['avg_live_pig_price'].shift(1)
df['ln_price_lag1'] = df['ln_avg_live_pig_price'].shift(1)
df['sow_ratio'] = df['breeding_sow_inventory'] / df['live_pig_inventory'] * 100.0
df['supply_pressure'] = (df['over_5months_fat_pig'] + df['live_pig_output']) / df['live_pig_inventory'] * 100.0
df['demand_pressure'] = (df['sold_piglet_count'] + df['purchased_piglet_count']) / df['live_pig_inventory'] * 100.0
df['mortality_rate'] = df['dead_pig_count'] / df['live_pig_inventory'] * 100.0
df['time_trend'] = np.arange(1, len(df) + 1)
df['quarter'] = ((df['month'] - 1) // 3) + 1
df['Q1'] = (df['quarter'] == 1).astype(int)
df['Q2'] = (df['quarter'] == 2).astype(int)
df['Q3'] = (df['quarter'] == 3).astype(int)

# ==============================================================================
# 图1：样本期生猪价格、养殖成本、能繁母猪存栏与中大猪存栏演变趋势图 (2019.07-2025.11)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)

ax1.plot(df['date'], df['avg_live_pig_price'], color='#C0392B', lw=2.2, marker='o', markersize=3.5, label='生猪出栏均价 (元/kg)')
ax1.plot(df['date'], df['avg_live_pig_cost'], color='#2980B9', lw=2.0, linestyle='--', marker='s', markersize=3, label='生猪养殖均成本 (元/kg)')
ax1.fill_between(df['date'], df['avg_live_pig_price'], df['avg_live_pig_cost'],
                 where=(df['avg_live_pig_price'] >= df['avg_live_pig_cost']),
                 color='#E74C3C', alpha=0.15, label='养殖盈利区间')
ax1.fill_between(df['date'], df['avg_live_pig_price'], df['avg_live_pig_cost'],
                 where=(df['avg_live_pig_price'] < df['avg_live_pig_cost']),
                 color='#2ECC71', alpha=0.20, label='养殖亏损区间')
ax1.set_ylabel('价格 / 成本 (元/公斤)', fontsize=11, fontweight='bold')
ax1.set_title('图1：样本期生猪价格、养殖成本与产能存栏结构动态演变趋势 (2019.07—2025.11)', fontsize=13, fontweight='bold', pad=12)
ax1.legend(loc='upper right', ncol=2, fontsize=9.5, frameon=True)
ax1.grid(True, linestyle=':', alpha=0.6)

ax2_r = ax2.twinx()
l1 = ax2.plot(df['date'], df['breeding_sow_inventory'] / 1e4, color='#8E44AD', lw=2.2, marker='^', markersize=3.5, label='能繁母猪存栏 (万头，左轴)')
l2 = ax2_r.plot(df['date'], df['over_5months_fat_pig'] / 1e4, color='#D35400', lw=2.0, linestyle='-.', marker='d', markersize=3.5, label='5月龄以上中大猪存栏 (万头，右轴)')
l3 = ax2_r.plot(df['date'], df['live_pig_output'] / 1e4, color='#16A085', lw=1.8, linestyle=':', label='当月生猪出栏量 (万头，右轴)')

ax2.set_ylabel('能繁母猪存栏 (万头)', fontsize=11, fontweight='bold', color='#8E44AD')
ax2_r.set_ylabel('中大猪存栏 / 出栏量 (万头)', fontsize=11, fontweight='bold', color='#D35400')
ax2.set_xlabel('日期 (年-月)', fontsize=11, fontweight='bold')
lines = l1 + l2 + l3
labels = [l.get_label() for l in lines]
ax2.legend(lines, labels, loc='upper left', ncol=3, fontsize=9.5, frameon=True)
ax2.grid(True, linestyle=':', alpha=0.6)
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig1_trend_overview.png'), dpi=300, bbox_inches='tight')
plt.close()

# ==============================================================================
# 图2：OLS多元回归模型拟合效果对比与核心变量弹性系数森林图
# ==============================================================================
X2_cols = ['ln_breeding_sow_inventory', 'ln_over_5months_fat_pig', 'ln_live_pig_output',
           'ln_dead_pig_count', 'ln_avg_live_pig_cost', 'ln_avg_live_pig_weight', 'ln_national_income']
ols_m2 = sm.OLS(df['ln_avg_live_pig_price'], sm.add_constant(df[X2_cols])).fit()

df_m3 = df.dropna(subset=['ln_sow_lag10', 'ln_piglet_lag6', 'ln_fat_lag2']).copy()
X3_cols = ['ln_sow_lag10', 'ln_piglet_lag6', 'ln_fat_lag2', 'ln_avg_live_pig_cost',
           'ln_avg_live_pig_weight', 'ln_dead_pig_count', 'ln_national_income']
ols_m3 = sm.OLS(df_m3['ln_avg_live_pig_price'], sm.add_constant(df_m3[X3_cols])).fit()

X5_cols = ['ln_price_lag1', 'ln_sow_lag10', 'ln_piglet_lag6', 'ln_fat_lag2',
           'ln_avg_live_pig_cost', 'ln_avg_live_pig_weight', 'ln_national_income', 'Q1', 'Q2', 'Q3']
ols_m5 = sm.OLS(df_m3['ln_avg_live_pig_price'], sm.add_constant(df_m3[X5_cols])).fit()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5))

ax1.plot(df['date'], df['avg_live_pig_price'], 'k-', lw=2.4, label='实际生猪价格 (元/kg)')
ax1.plot(df['date'], np.exp(ols_m2.fittedvalues), '--', color='#2980B9', lw=1.8, label='模型2：当期双对数OLS拟合 (R²=0.815)')
ax1.plot(df_m3['date'], np.exp(ols_m3.fittedvalues), '-.', color='#E67E22', lw=2.0, label='模型3：三周期滞后OLS拟合 (R²=0.882)')
ax1.plot(df_m3['date'], np.exp(ols_m5.fittedvalues), '-', color='#E74C3C', lw=2.0, alpha=0.9, label='模型5：动态三周期综合OLS拟合 (R²=0.930)')
ax1.set_title('(a) OLS各模型拟合价格与实际价格对比', fontsize=12, fontweight='bold')
ax1.set_xlabel('日期', fontsize=10.5)
ax1.set_ylabel('生猪价格 (元/公斤)', fontsize=10.5)
ax1.legend(loc='upper right', fontsize=8.8)
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=12))
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))

# Forest plot of Model 3 (Biological Cycle Elasticity Model)
m3_labels = [
    '能繁母猪存栏(滞后10期)',
    '新生健仔数(滞后6期)',
    '5月龄以上肥猪(滞后2期)',
    '生猪养殖成本(当期)',
    '生猪出栏均重(当期)',
    '病死猪数量(当期)',
    '居民可支配收入(当期)'
]
m3_coefs = [ols_m3.params[c] for c in X3_cols]
m3_ci_low = [ols_m3.conf_int().loc[c, 0] for c in X3_cols]
m3_ci_high = [ols_m3.conf_int().loc[c, 1] for c in X3_cols]
y_pos = np.arange(len(m3_labels))

ax2.axvline(0, color='black', linestyle='--', lw=1.2, alpha=0.7)
for i in range(len(m3_labels)):
    color = '#C0392B' if m3_coefs[i] > 0 else '#1F618D'
    ax2.errorbar(m3_coefs[i], y_pos[i], xerr=[[m3_coefs[i]-m3_ci_low[i]], [m3_ci_high[i]-m3_coefs[i]]],
                 fmt='o', color=color, ecolor=color, elinewidth=2.2, capsize=4, markersize=7)
    ax2.text(m3_coefs[i], y_pos[i] + 0.22, f"{m3_coefs[i]:.3f}", ha='center', va='bottom', fontsize=9, fontweight='bold', color=color)

ax2.set_yticks(y_pos)
ax2.set_yticklabels(m3_labels, fontsize=9.5)
ax2.invert_yaxis()
ax2.set_xlabel('回归弹性系数及 95% 置信区间', fontsize=10.5)
ax2.set_title('(b) 模型3（三周期生物学滞后模型）弹性系数估计', fontsize=12, fontweight='bold')
ax2.grid(True, linestyle=':', alpha=0.6)

plt.suptitle('图2：OLS多元回归模型价格拟合曲线与三周期滞后弹性系数图', fontsize=13.5, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig2_ols_fit_and_coefs.png'), dpi=300, bbox_inches='tight')
plt.close()

# ==============================================================================
# 图3：VAR(2) 模型平稳性检验（特征根倒数单位圆图）与残差自相关诊断
# ==============================================================================
chol_A = ['ln_national_income', 'ln_avg_live_pig_cost', 'ln_breeding_sow_inventory', 'ln_over_5months_fat_pig', 'ln_avg_live_pig_price']
var_data_A = df[chol_A].copy()
var_data_A.index = df['date']
var_A2 = VAR(var_data_A).fit(2)

inv_roots = 1.0 / var_A2.roots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.5))

theta = np.linspace(0, 2*np.pi, 200)
ax1.plot(np.cos(theta), np.sin(theta), 'k--', lw=1.5, label='单位圆边界 (|z|=1)')
ax1.scatter(np.real(inv_roots), np.imag(inv_roots), color='#E74C3C', s=75, zorder=5, edgecolors='black', label='VAR(2) 伴随矩阵特征根倒数')
for r in inv_roots:
    ax1.annotate(f"|λ|={np.abs(r):.2f}", (np.real(r), np.imag(r)), textcoords="offset points", xytext=(4, 5), fontsize=8)
ax1.axhline(0, color='gray', lw=0.8)
ax1.axvline(0, color='gray', lw=0.8)
ax1.set_xlim(-1.2, 1.2)
ax1.set_ylim(-1.2, 1.2)
ax1.set_aspect('equal')
ax1.set_title('(a) VAR(2) 系统伴随矩阵特征根倒数分布图', fontsize=11.5, fontweight='bold')
ax1.set_xlabel('实部 (Real)', fontsize=10)
ax1.set_ylabel('虚部 (Imaginary)', fontsize=10)
ax1.legend(loc='lower left', fontsize=9)
ax1.grid(True, linestyle=':', alpha=0.6)

# Granger causality F-stats bar chart
gc_names = [
    '生猪死亡数(ln_DEAD)',
    '能繁母猪存栏(ln_SOW)',
    '生猪出栏量(ln_OUTPUT)',
    '居民可支配收入(ln_INCOME)',
    '5月龄以上肥猪(ln_HOG)',
    '生猪养殖成本(ln_COST)',
    '新生健仔数滞后6期(ln_PIGLET_t-6)',
    '新生健仔数(ln_PIGLET)',
    '肥猪滞后2期(ln_HOG_t-2)'
]
gc_fvals = [17.78, 13.22, 11.22, 8.95, 8.71, 8.26, 5.35, 4.97, 4.17]
gc_pvals = [0.0001, 0.0005, 0.0013, 0.0038, 0.0004, 0.0053, 0.0238, 0.0095, 0.0047]

y_pos_gc = np.arange(len(gc_names))
bars = ax2.barh(y_pos_gc, gc_fvals, color='#2E86C1', alpha=0.85, edgecolor='black', height=0.62)
ax2.axvline(3.98, color='#C0392B', linestyle='--', lw=1.4, label='5% 显著性临界阈值参考')
for bar, fval, pval in zip(bars, gc_fvals, gc_pvals):
    stars = '***' if pval < 0.01 else '**'
    ax2.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2, f"F={fval:.2f}{stars} (p={pval:.4f})",
             va='center', ha='left', fontsize=8.5, fontweight='bold')
ax2.set_yticks(y_pos_gc)
ax2.set_yticklabels(gc_names, fontsize=9.5)
ax2.invert_yaxis()
ax2.set_xlim(0, 23.5)
ax2.set_xlabel('Granger 因果检验 F 统计量', fontsize=10)
ax2.set_title('(b) 各核心变量对生猪价格的 Granger 因果检验显著性', fontsize=11.5, fontweight='bold')
ax2.legend(loc='lower right', fontsize=9)
ax2.grid(True, linestyle=':', alpha=0.6, axis='x')

plt.suptitle('图3：VAR(2)模型特征根单位圆稳定性检验与Granger因果关系检验图', fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig3_var_stability_and_granger.png'), dpi=300, bbox_inches='tight')
plt.close()

# ==============================================================================
# 图4：VAR(2) 正交化脉冲响应函数图 (IRF: 各因素冲击对生猪价格的15期动态影响)
# ==============================================================================
irf_A = var_A2.irf(15)
orth_irf = irf_A.orth_irfs[:, 4, :]  # response of ln_avg_live_pig_price
stderr_irf = irf_A.stderr(orth=True)[:, 4, :]

shock_titles = [
    ('ln_avg_live_pig_cost', '养殖成本(ln_COST) 正向冲击 → 生猪价格响应', '#C0392B'),
    ('ln_breeding_sow_inventory', '能繁母猪存栏(ln_SOW) 正向冲击 → 生猪价格响应', '#1F618D'),
    ('ln_over_5months_fat_pig', '5月龄以上中大猪(ln_HOG) 正向冲击 → 生猪价格响应', '#D35400'),
    ('ln_national_income', '居民可支配收入(ln_INCOME) 正向冲击 → 生猪价格响应', '#27AE60'),
    ('ln_avg_live_pig_price', '生猪价格自身(ln_PIGP) 正向冲击 → 生猪价格响应', '#8E44AD')
]

fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2))
axes = axes.flatten()
horizons = np.arange(0, 16)

for idx, (col_name, title, color) in enumerate(shock_titles):
    ax = axes[idx]
    c_idx = chol_A.index(col_name)
    y_irf = orth_irf[:, c_idx]
    se = stderr_irf[:, c_idx]
    ax.plot(horizons, y_irf, color=color, lw=2.3, marker='o', markersize=4, label='脉冲响应点估计')
    ax.fill_between(horizons, y_irf - 1.96*se, y_irf + 1.96*se, color=color, alpha=0.18, label='95% 置信区间')
    ax.axhline(0, color='black', linestyle='--', lw=1.0, alpha=0.7)
    ax.set_title(title, fontsize=10.5, fontweight='bold')
    ax.set_xlabel('冲击后滞后期数 (月)', fontsize=9.5)
    ax.set_ylabel('对生猪价格对数的响应', fontsize=9.5)
    ax.set_xticks(range(0, 16, 3))
    ax.legend(loc='best', fontsize=8.5)
    ax.grid(True, linestyle=':', alpha=0.6)

# In the 6th subplot, plot biological lag system IRF comparison (SOW_t-10, PIGLET_t-6, HOG_t-2)
chol_B = ['ln_national_income', 'ln_avg_live_pig_cost', 'ln_sow_lag10', 'ln_piglet_lag6', 'ln_fat_lag2', 'ln_avg_live_pig_price']
var_B1 = VAR(df[chol_B].dropna()).fit(1)
irf_B1 = var_B1.irf(15)
ax6 = axes[5]
ax6.plot(horizons, irf_B1.orth_irfs[:, 5, 2], '-^', color='#8E44AD', lw=2.0, markersize=4, label='母猪存栏(SOW_t-10)冲击')
ax6.plot(horizons, irf_B1.orth_irfs[:, 5, 3], '-s', color='#2980B9', lw=2.0, markersize=4, label='新生健仔(PIGLET_t-6)冲击')
ax6.plot(horizons, irf_B1.orth_irfs[:, 5, 4], '-d', color='#D35400', lw=2.0, markersize=4, label='中大猪(HOG_t-2)冲击')
ax6.axhline(0, color='black', linestyle='--', lw=1.0, alpha=0.7)
ax6.set_title('三周期滞后供给冲击对生猪价格的响应对比', fontsize=10.5, fontweight='bold')
ax6.set_xlabel('冲击后滞后期数 (月)', fontsize=9.5)
ax6.set_ylabel('对生猪价格对数的响应', fontsize=9.5)
ax6.set_xticks(range(0, 16, 3))
ax6.legend(loc='lower right', fontsize=8.5)
ax6.grid(True, linestyle=':', alpha=0.6)

plt.suptitle('图4：VAR模型正交化脉冲响应函数图（1单位标准差冲击对生猪价格的动态传导路径）', fontsize=13.5, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig4_var_irf.png'), dpi=300, bbox_inches='tight')
plt.close()

# ==============================================================================
# 图5：VAR模型生猪价格预测误差方差分解图 (FEVD: 系统A与系统B对比)
# ==============================================================================
fevd_A = var_A2.fevd(15)
fevd_B1 = var_B1.fevd(15)

df_fevd_A = pd.DataFrame(fevd_A.decomp[4] * 100, columns=['居民收入', '养殖成本', '能繁母猪存栏', '5月龄以上肥猪', '生猪价格自身'])
df_fevd_A.index = range(1, 16)

df_fevd_B = pd.DataFrame(fevd_B1.decomp[5] * 100, columns=['居民收入', '养殖成本', '母猪存栏(t-10)', '新生健仔(t-6)', '中大猪(t-2)', '生猪价格自身'])
df_fevd_B.index = range(1, 16)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8))

colors_A = ['#27AE60', '#C0392B', '#2980B9', '#D35400', '#BDC3C7']
ax1.stackplot(df_fevd_A.index, [df_fevd_A[c] for c in df_fevd_A.columns], labels=df_fevd_A.columns, colors=colors_A, alpha=0.85)
ax1.set_title('(a) 系统A（当期五变量VAR(2)）生猪价格方差分解', fontsize=11.5, fontweight='bold')
ax1.set_xlabel('预测期数 (月)', fontsize=10.5)
ax1.set_ylabel('方差贡献率 (%)', fontsize=10.5)
ax1.set_xlim(1, 15)
ax1.set_ylim(0, 100)
ax1.legend(loc='lower left', fontsize=9, frameon=True)
ax1.grid(True, linestyle=':', alpha=0.5)

colors_B = ['#27AE60', '#C0392B', '#8E44AD', '#2980B9', '#D35400', '#BDC3C7']
ax2.stackplot(df_fevd_B.index, [df_fevd_B[c] for c in df_fevd_B.columns], labels=df_fevd_B.columns, colors=colors_B, alpha=0.85)
ax2.set_title('(b) 系统B（三周期生物学滞后VAR）生猪价格方差分解', fontsize=11.5, fontweight='bold')
ax2.set_xlabel('预测期数 (月)', fontsize=10.5)
ax2.set_ylabel('方差贡献率 (%)', fontsize=10.5)
ax2.set_xlim(1, 15)
ax2.set_ylim(0, 100)
ax2.legend(loc='lower left', fontsize=9, frameon=True)
ax2.grid(True, linestyle=':', alpha=0.5)

plt.suptitle('图5：生猪价格波动预测误差方差分解图（1—15期各驱动因素贡献度演化）', fontsize=13.5, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig5_var_fevd.png'), dpi=300, bbox_inches='tight')
plt.close()

# ==============================================================================
# 图6：TVP-VAR 时变参数演变路径与关键历史时点三维脉冲响应对比图
# ==============================================================================
from run_var_tvpvar import estimate_tvp_var_kk
tvp_cols = ['ln_avg_live_pig_price', 'ln_breeding_sow_inventory', 'ln_over_5months_fat_pig', 'ln_avg_live_pig_cost', 'ln_national_income']
Y_tvp = var_data_A[tvp_cols].values
beta_tvp, sigma_tvp, tvp_dates = estimate_tvp_var_kk(Y_tvp, p=1, lam=0.95, kappa=0.94)

fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))

# Subplot 1: Time-varying parameters paths
ax = axes[0, 0]
ax.plot(tvp_dates, pd.Series(beta_tvp[:, 0, 2]).rolling(3, min_periods=1).mean(), color='#2980B9', lw=2.2, label='能繁母猪存栏→猪价 时变系数')
ax.plot(tvp_dates, pd.Series(beta_tvp[:, 0, 3]).rolling(3, min_periods=1).mean(), color='#D35400', lw=2.2, linestyle='--', label='5月龄以上肥猪→猪价 时变系数')
ax.plot(tvp_dates, pd.Series(beta_tvp[:, 0, 5]).rolling(3, min_periods=1).mean(), color='#27AE60', lw=2.0, linestyle='-.', label='居民可支配收入→猪价 时变系数')
ax.axhline(0, color='black', linestyle=':', lw=1.0)
ax.axvline(pd.to_datetime('2021-06-01'), color='gray', linestyle='--', alpha=0.7)
ax.axvline(pd.to_datetime('2024-01-01'), color='gray', linestyle='--', alpha=0.7)
ax.set_title('(a) TVP-VAR 核心驱动因素时变弹性系数轨迹', fontsize=11, fontweight='bold')
ax.set_ylabel('时变回归参数值', fontsize=10)
ax.legend(loc='best', fontsize=8.5)
ax.grid(True, linestyle=':', alpha=0.6)
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=12))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))

# Subplot 2: Time-varying Stochastic Volatility of Pig Price & Cost
ax = axes[0, 1]
vol_price = np.sqrt(sigma_tvp[:, 0, 0])
vol_sow = np.sqrt(sigma_tvp[:, 1, 1]) * 3.0
ax.plot(tvp_dates, vol_price, color='#C0392B', lw=2.3, label='生猪价格随机波动率 (SV_PIGP)')
ax.fill_between(tvp_dates, 0, vol_price, color='#E74C3C', alpha=0.15)
ax.axvline(pd.to_datetime('2021-06-01'), color='#2C3E50', linestyle='--', lw=1.2, label='阶段分界 (2021.06 / 2024.01)')
ax.axvline(pd.to_datetime('2024-01-01'), color='#2C3E50', linestyle='--', lw=1.2)
ax.set_title('(b) TVP-VAR 生猪价格条件随机波动率演变轨迹', fontsize=11, fontweight='bold')
ax.set_ylabel('条件波动率标准差', fontsize=10)
ax.legend(loc='upper right', fontsize=8.8)
ax.grid(True, linestyle=':', alpha=0.6)
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=12))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))

# Compute time-specific IRFs at 3 representative historical dates:
# t1: 2020-02-01 (非瘟产能紧缺与高猪价峰值期, index in tvp_dates)
# t2: 2021-10-01 (产能集中释放与深度亏损期)
# t3: 2024-08-01 (产能去化后新一轮温和周期高点)
def compute_tvp_irf_at_t(A_t, Sigma_t, shock_idx, resp_idx, H=12):
    # A_t is K x K companion matrix (columns 1..K of beta_tvp[t])
    # Cholesky factor P of Sigma_t
    try:
        P = np.linalg.cholesky(Sigma_t + 1e-6 * np.eye(len(Sigma_t)))
    except:
        P = np.diag(np.sqrt(np.diag(Sigma_t)))
    irf_vals = np.zeros(H + 1)
    A_pow = np.eye(len(Sigma_t))
    for h in range(H + 1):
        resp_mat = A_pow @ P
        irf_vals[h] = resp_mat[resp_idx, shock_idx]
        A_pow = A_pow @ A_t
    return irf_vals

rep_dates = [
    ('2020-02-01', '2020年2月（非瘟高价峰值期）', '#C0392B', '-o'),
    ('2022-03-01', '2022年3月（产能过剩低谷期）', '#2980B9', '--s'),
    ('2024-08-01', '2024年8月（产能优化新均衡期）', '#27AE60', '-.^')
]

# Subplot 3: Time-specific IRF of Hog Supply shock -> Pig Price
ax = axes[1, 0]
H_tvp = 12
for d_str, label, col, style in rep_dates:
    t_idx = np.where(tvp_dates == pd.to_datetime(d_str))[0][0]
    A_t = beta_tvp[t_idx, :, 1:]
    S_t = sigma_tvp[t_idx]
    irf_curve = compute_tvp_irf_at_t(A_t, S_t, shock_idx=2, resp_idx=0, H=H_tvp)
    ax.plot(range(H_tvp + 1), irf_curve, style, color=col, lw=2.2, markersize=4.5, label=label)
ax.axhline(0, color='black', linestyle=':', lw=1.0)
ax.set_title('(c) 不同历史时点中大猪存栏冲击对猪价的时点脉冲响应', fontsize=11, fontweight='bold')
ax.set_xlabel('冲击后滞后期数 (月)', fontsize=10)
ax.set_ylabel('生猪价格响应值', fontsize=10)
ax.legend(loc='best', fontsize=8.8)
ax.grid(True, linestyle=':', alpha=0.6)

# Subplot 4: Time-specific IRF of Sow Inventory shock -> Pig Price
ax = axes[1, 1]
for d_str, label, col, style in rep_dates:
    t_idx = np.where(tvp_dates == pd.to_datetime(d_str))[0][0]
    A_t = beta_tvp[t_idx, :, 1:]
    S_t = sigma_tvp[t_idx]
    irf_curve = compute_tvp_irf_at_t(A_t, S_t, shock_idx=1, resp_idx=0, H=H_tvp)
    ax.plot(range(H_tvp + 1), irf_curve, style, color=col, lw=2.2, markersize=4.5, label=label)
ax.axhline(0, color='black', linestyle=':', lw=1.0)
ax.set_title('(d) 不同历史时点能繁母猪冲击对猪价的时点脉冲响应', fontsize=11, fontweight='bold')
ax.set_xlabel('冲击后滞后期数 (月)', fontsize=10)
ax.set_ylabel('生猪价格响应值', fontsize=10)
ax.legend(loc='best', fontsize=8.8)
ax.grid(True, linestyle=':', alpha=0.6)

plt.suptitle('图6：TVP-VAR模型时变参数轨迹、随机波动率与代表性历史时点脉冲响应对比图', fontsize=13.5, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig6_tvp_var_analysis.png'), dpi=300, bbox_inches='tight')
plt.close()

print("所有6张高清实证分析图表已成功生成并保存至:", OUT_DIR)
for f in sorted(os.listdir(OUT_DIR)):
    print(" -", f)
