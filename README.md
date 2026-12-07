# 生猪价格形成机制实证分析 · China Hog Price Empirical Analysis

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![statsmodels](https://img.shields.io/badge/statsmodels-OLS%20%7C%20VAR%20%7C%20VECM-4B8BBE)](https://www.statsmodels.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

基于 **2019 年 7 月—2025 年 11 月** 全国月度生猪全产业链监测数据与城乡居民收入数据，按照
「静态基准与生物学时滞检验（OLS） → 多变量动态交互与长期均衡修正（VAR / VECM） → 参数状态演进与时点冲击异质性识别（TVP-VAR）」
的递进逻辑，对我国生猪价格形成机制与动态传导规律开展的完整可复现实证研究。

> 本仓库为国家大学生创新创业训练计划项目（编号 S202610487158）的配套代码与数据归档，
> 全部图表与结论可由 `code/` 下三个脚本一键复现。

---

## 目录

- [核心发现](#核心发现)
- [目录结构](#目录结构)
- [数据说明](#数据说明)
- [环境与运行](#环境与运行)
- [方法框架](#方法框架)
- [图表预览](#图表预览)
- [结果文件](#结果文件)
- [引用方式](#引用方式)
- [许可协议](#许可协议)

---

## 核心发现

1. **「10 + 6 + 2」三周期生物学时滞是解构猪价形成机制的核心钥匙。**
   忽略生猪生物学生长周期的当期回归，会因「高猪价刺激当期扩繁」的联立内生性而掩盖母猪产能的真实作用。
   显式引入滞后 10 期能繁母猪存栏（弹性 **-1.0219**）、滞后 6 期新生健仔数（弹性 **-0.4127**）、
   滞后 2 期 5 月龄以上中大猪存栏后，模型解释力跃升至 **88.22%—93.04%**。

2. **短期由惯性与压栏行为放大，中长期由产能周期与成本收入锚定。**
   短期（1—3 个月）猪价波动逾 90% 源于自身预期惯性与养殖成本冲击，涨价期「压栏增重」（出栏均重弹性 **+3.2823**）显著放大涨幅；
   长期（12—15 个月）能繁母猪与中大猪存栏方差贡献率升至 **31.92%**（三周期滞后系统中达 39.01%）。
   VECM 显示短期偏离长期均衡时，系统以每月 **18.02%** 的速度（α = -0.1802）收敛修复，价格偏离半衰期约 3.5 个月。

3. **2024 年以来呈现「波动率显著收敛、产能调控传导顺畅」的新特征。**
   TVP-VAR 估计显示，2024—2025 年阶段生猪价格条件随机波动率较 2019—2023 年下降 **34.3%**
   （0.120—0.135 → 0.068—0.083），价格自身惯性参数标准差收敛 **71.1%**；
   能繁母猪存栏冲击由复产期的正向共变转为标准负向抑制响应，逆周期产能调控渠道已疏通。

---

## 目录结构

```
.
├── code/
│   ├── run_empirical_analysis.py   # 数据清洗对齐 + 递进式 OLS + 平稳性/协整检验
│   ├── run_var_tvpvar.py           # VAR / VECM / Granger / IRF / FEVD / TVP-VAR 估计
│   └── generate_charts.py          # 6 张实证分析图表（300 dpi）
├── data/
│   ├── 生猪数据_月度汇总_加权平均.xlsx              # 原始月度汇总数据（2019.07—2025.11，77 obs）
│   ├── 生猪与宏观收入_月度清洗对齐数据_201907_202511.xlsx  # 时序错位修正后的建模数据集
│   ├── 全国人均_月度数据.csv / 全国人均.csv         # 全国居民人均可支配收入
│   └── 农村收入.csv / 城镇居民.csv                  # 城乡分项（季度累计值）
├── figures/                        # fig1—fig6 实证图表输出目录
├── docs/
│   ├── 生猪价格实证分析报告_OLS与VAR及TVP-VAR模型.pdf
│   ├── 生猪价格实证分析报告_OLS与VAR及TVP-VAR模型.docx
│   └── ppt/
│       ├── 生猪价格形成机制研究_大创中期汇报.pptx      # 22 页，中期检查答辩用
│       ├── 生猪价格VAR模型研究进展汇报.pptx            # 24 页，阶段性研究汇报
│       └── 生猪价格研究进度汇报_升级美化版.pptx        # 15 页，精简版进度汇报
├── requirements.txt
└── sync.sh / 同步上传.bat            # 一键提交并推送到 GitHub
```

---

## 数据说明

| 数据 | 来源 | 说明 |
| --- | --- | --- |
| 生猪月度全产业链监测数据 | 项目组整理的定点监测养殖场加权汇总 | 2019-07 至 2025-11，77 个月度观测，覆盖存栏、繁育、出栏、成本、价格、疫病等 14 个指标 |
| 居民人均可支配收入 | 国家统计局 | 全国及城镇/农村分项，季度累计值按月度插值对齐 |

**已发现的原始数据质量问题（已在代码中修正）：** 原始 Excel 第 6 行（索引第 4 条记录）的「2020 年 10 月」数据被错误穿插在「2019 年 9 月」与「2019 年 10 月」之间。
若直接构造滞后变量或截断前 4 行，会造成 2019 与 2020 年序列断裂并产生伪滞后相关。
`run_empirical_analysis.py` 通过正则解析 `year/month` 字段重建标准时间索引，确认 77 个观测无缺失、无重复。

> **数据边界**：全量微观养殖场底层监测数据涉及商业与行业保密要求，未随仓库公开。
> 仓库仅包含由全量监测库聚合生成的月度加权平均序列；`data/` 中数据仅用于学术复现，请勿用于商业用途。

---

## 环境与运行

```bash
git clone https://github.com/Transformer-five/hog-price-empirical-analysis.git
cd hog-price-empirical-analysis
pip install -r requirements.txt
```

按顺序执行（脚本使用相对路径，`OUT_DIR` 自动指向 `figures/`，无需改动任何路径）：

```bash
python code/run_empirical_analysis.py   # 清洗对齐 → 生成 data/ 清洗数据集 → OLS 与检验结果（控制台输出）
python code/run_var_tvpvar.py           # VAR/VECM/TVP-VAR 估计（控制台输出）
python code/generate_charts.py          # 输出 figures/fig1—fig6（300 dpi）
```

环境要求：Python ≥ 3.10，依赖 `numpy / pandas / openpyxl / statsmodels / matplotlib`。
中文标注需要系统安装 `SimHei` 或 `Microsoft YaHei` 字体（脚本已按此顺序回退，缺失时自动降级为 `DejaVu Sans`）。

---

## 方法框架

| 层级 | 模型 | 设定与作用 |
| --- | --- | --- |
| 静态基准 | OLS 模型 1 | 当期基本面水平模型（N=77），价格对存栏、出栏、成本、均重、疫病、收入的直接回归 |
| 静态基准 | OLS 模型 2 | 当期双对数弹性模型（N=77），消除量纲差异 |
| 静态基准 | OLS 模型 3 | 三周期生物学滞后对数模型（N=67），引入滞后 10/6/2 期供给变量 |
| 静态基准 | OLS 模型 4 | 动态结构比率与季节综合模型（N=76），母猪占比、供应压力比、需求压力比、死亡率、趋势与季度虚拟变量 |
| 静态基准 | OLS 模型 5 | 动态三周期滞后综合对数模型（N=67），叠加价格惯性 `ln_price_lag1` 与季度效应 |
| 动态系统 | VAR | 五变量系统，ADF 平稳性检验、滞后阶数选择、Granger 因果、正交脉冲响应、方差分解 |
| 长期均衡 | VECM | Johansen 协整检验、误差修正项与收敛速度 α 估计 |
| 时变参数 | TVP-VAR | Koop & Korobilis (2013) 遗忘因子状态空间卡尔曼滤波 + EWMA 随机波动率（λ=0.95, κ=0.94），三阶段动态参数与时点脉冲响应对比 |

每个 OLS 模型同时输出 VIF 共线性诊断、Breusch-Pagan 异方差检验、Breusch-Godfrey 自相关检验与稳健标准误结果。

---

## 图表预览

| 图 1：价格、成本与产能存栏结构演变 | 图 2：OLS 拟合与系数 |
| --- | --- |
| ![fig1](figures/fig1_trend_overview.png) | ![fig2](figures/fig2_ols_fit_and_coefs.png) |

| 图 3：VAR 稳定性与 Granger 因果 | 图 4：VAR 正交脉冲响应 |
| --- | --- |
| ![fig3](figures/fig3_var_stability_and_granger.png) | ![fig4](figures/fig4_var_irf.png) |

| 图 5：方差分解（FEVD） | 图 6：TVP-VAR 时变参数、随机波动率与时点脉冲响应 |
| --- | --- |
| ![fig5](figures/fig5_var_fevd.png) | ![fig6](figures/fig6_tvp_var_analysis.png) |

---

## 结果文件

- `docs/生猪价格实证分析报告_OLS与VAR及TVP-VAR模型.pdf` — 完整实证分析报告（含 5 张估计结果表、TVP-VAR 三阶段对比表与政策建议）
- `figures/fig1—fig6` — 报告全部图表，300 dpi 可直接用于论文与答辩
- `docs/ppt/` — 三份汇报演示文稿：中期检查答辩（22 页）、VAR 模型研究进展（24 页）、进度汇报精简版（15 页）

> **隐私说明**：全部文档中的项目负责人、指导教师姓名已替换为 `×××`，文档属性中的作者信息亦已清空；
> 项目编号 S202610487158 与单位信息作为项目标识保留。

---

## 更新与同步

本仓库目录即为日常工作的唯一规范副本，**代码改动请在 `code/` 中进行**：脚本使用相对路径，
重新估计后图表会直接写入 `figures/`、清洗后数据写入 `data/`，无需手工搬运文件。

更新完成后，任选一种方式同步到 GitHub：

```bash
# 方式一：命令行（可自定义提交信息）
./sync.sh
./sync.sh "补充 2026 年 1 月数据并重估 TVP-VAR"

# 方式二：Windows 双击「同步上传.bat」
```

脚本会自动 `git add -A` → 提交 → 推送到 `main`。若工作区无改动则直接退出，不会产生空提交。

> 提示：若推送时报 `CONNECT tunnel failed` 或认证失败，多为本地代理/VPN 未对 Git 生效。
> 可先在 Git Bash 中执行一次 `git push` 确认凭据与代理，再回到双击方式。

> 原始工作目录中的第三方文献 PDF、项目申报书与中期检查表等行政材料未纳入本仓库（见 `.gitignore`），
> 仅保留可公开的代码、数据、图表与研究报告。

---

## 引用方式

如本研究的方法或数据对您的工作有帮助，请引用：

```bibtex
@misc{wu2026hogprice,
  title  = {生猪价格形成机制实证分析：基于 OLS、VAR/VECM 与 TVP-VAR 模型},
  author = {{S202610487158 项目组}},
  year   = {2026},
  note   = {国家大学生创新创业训练计划项目 S202610487158},
  url    = {https://github.com/Transformer-five/hog-price-empirical-analysis}
}
```

---

## 许可协议

代码以 [MIT License](LICENSE) 发布。
`data/` 与 `docs/` 中的数据集与研究报告采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 协议，**仅限学术研究与教学使用，不得用于商业目的**。

---

## 项目信息

- 项目名称：生猪价格形成机制研究（国家大学生创新创业训练计划，编号 S202610487158）
- 项目类型：国家大学生创新创业训练计划　|　单位：华中科技大学管理学院
- 项目负责人与指导教师姓名已隐去，如需署名信息请通过 Issues 联系
- 问题反馈：欢迎通过 [Issues](https://github.com/Transformer-five/hog-price-empirical-analysis/issues) 交流
