# Code for the manuscript

**Paper**: *Constructing the Stationary Densities of One-Dimensional Drift-Confined PDMPs*
(working file `stationary_densities_ver8.tex`, SHA256 `C8DB8113…23C7F79E`, 24 pp.)

This directory contains **only the code that produces the figures and tables of the paper**.
Diagnostic and exploratory scripts are not included.

**中文说明见下半部分（第二语言：中文）。**

---

## 1. Layout

```
figures/        figure pipeline (data + pgfplots sources)
  compute_profiles.py       writes thresholds.dat, inflow.dat, chain.dat
  plot_styles.tex           shared pgfplots/TikZ style used by the figure sources
  interior_classification.tex  endpoint_classification.tex
  four_thresholds.tex          global_profiles.tex
  critical_inflow.tex          chain_profiles.tex
  *.dat                     data read by the figure sources
numerics/       produces the numbers of Tables 1–3
  check_matching.py         Table 1, Table 2, and figures/profile_1.dat,
                            figures/profile_2.dat; writes arcsine.dat, four_state.dat
  check_critical_occupation.py   Table 3 (Monte Carlo path estimates and standard errors)
  check_four_state_threshold.m   MATLAB; independent check of the four-state moments
  arcsine.dat, four_state.dat    the tables as printed
verification/   an independent solver and its cross-checks
  fluxmatch.py              flux-matching solver (least squares, eps-truncated system)
  run_tables.py             recomputes Tables 1 and 2 and compares to the printed values
  mc_mass.py                Monte Carlo for Table 3
  verify_marginals.py       marginals, Pr(I=2)=1/5, E[X], Pr(X<0), logarithmic coefficients
  verify_profiles.py        checks figures/profile_1.dat, profile_2.dat and step halving
```

## 2. Requirements

- Python 3 with **NumPy** (measured here with Python 3.12 / NumPy 2.3.5).
- A TeX distribution with **pgfplots** (TeX Live 2024 here) to build the figures.
- **MATLAB** (or GNU Octave) only for `numerics/check_four_state_threshold.m`.

No other packages are used.

## 3. How to reproduce

Run everything **from this directory**.

```bash
# 1) figure data (thresholds.dat, inflow.dat, chain.dat)
python figures/compute_profiles.py

# 2) Tables 1 and 2, and the two global-profile data files
python numerics/check_matching.py

# 3) Table 3: Monte Carlo path estimates and standard errors
python numerics/check_critical_occupation.py

# 4) independent endpoint check (MATLAB)
matlab -batch "addpath('numerics'); check_four_state_threshold"
```

Figures (each `.tex` is standalone; `plot_styles.tex` is read relative to this directory):

```bash
pdflatex -output-directory=figures figures/interior_classification.tex
pdflatex -output-directory=figures figures/endpoint_classification.tex
pdflatex -output-directory=figures figures/four_thresholds.tex
pdflatex -output-directory=figures figures/global_profiles.tex
pdflatex -output-directory=figures figures/critical_inflow.tex
pdflatex -output-directory=figures figures/chain_profiles.tex
```

## 4. Which script produces what

| Paper item | Script | Data file |
|---|---|---|
| Table 1 — comparison with the arcsine law (§5.4) | `numerics/check_matching.py` | `numerics/arcsine.dat` |
| Table 2 — four-mode crossing match (§6) | `numerics/check_matching.py` | `numerics/four_state.dat` |
| Table 3 — joint mass in modes 1 and 2 (§6) | `numerics/check_critical_occupation.py` | printed to stdout |
| Figure 1 — `interior_classification` | `figures/interior_classification.tex` | formula only |
| Figure 2 — `endpoint_classification` | `figures/endpoint_classification.tex` | formula only |
| Figure 3 — `four_thresholds` | `figures/four_thresholds.tex` | `figures/thresholds.dat` ← `figures/compute_profiles.py` |
| Figure 4 — `global_profiles` | `figures/global_profiles.tex` | `figures/profile_1.dat`, `profile_2.dat` ← `numerics/check_matching.py` |
| Figure 5 — `critical_inflow` | `figures/critical_inflow.tex` | `figures/inflow.dat` ← `figures/compute_profiles.py` |
| Figure 6 — `chain_profiles` | `figures/chain_profiles.tex` | `figures/chain.dat` ← `figures/compute_profiles.py` |

## 5. Independent checks (`verification/`)

```bash
python verification/run_tables.py        # Tables 1–2 vs. the printed values
python verification/mc_mass.py           # Table 3
python verification/verify_marginals.py  # global quantities of §6
python verification/verify_profiles.py   # Figure 4 data and step halving
```

`fluxmatch.py` solves the same matching system by a different route (logarithmic coordinate,
RK4, least squares) and is used only for these cross-checks.

## 6. Notes

- **Reproducibility (measured)**: re-running `figures/compute_profiles.py` and
  `numerics/check_matching.py` regenerates all five `figures/*.dat` and both
  `numerics/*.dat` **byte-for-byte** as they stand here.
- **Runtimes (measured, NumPy 2.3.5)**: `compute_profiles.py` 32 s; `check_matching.py` 6 s;
  `run_tables.py` 15 s; `mc_mass.py` 91 s; `verify_marginals.py` 6 s; `verify_profiles.py` 10 s.
- **Step-halving statements of §5.4** are produced by `numerics/check_matching.py`:
  two-mode $L^1$ change ≤ 3.25·10⁻¹⁰ (paper: "at most 3.3·10⁻¹⁰"), four-mode observables
  change ≤ 2.57·10⁻¹¹ (paper: "at most 2.6·10⁻¹¹").
  `verification/verify_profiles.py` prints the same test with a *different* solver, so its
  numbers are not expected to coincide digit for digit with the printed ones.
- Monte Carlo settings: 256 paths, burn-in 100, observation time 2000. The default seed is
  `20261121` in `numerics/check_critical_occupation.py` (this is the code behind Table 3) and
  `20261205` in `verification/mc_mass.py`.
- All data files are plain text with a header line.

---
---

# 论文配套代码说明

**论文**：《Constructing the Stationary Densities of One-Dimensional Drift-Confined PDMPs》
（工作文件 `stationary_densities_ver8.tex`，SHA256 `C8DB8113…23C7F79E`，24 页）

本目录**只收论文定稿所用到、能产生图表的那部分代码**；调试、探查类脚本一律不放。

## 1. 目录结构

```
figures/        作图流水线（数据 + pgfplots 源文件）
  compute_profiles.py       生成 thresholds.dat、inflow.dat、chain.dat
  plot_styles.tex           各图源文件共用的 pgfplots/TikZ 样式
  interior_classification.tex  endpoint_classification.tex
  four_thresholds.tex          global_profiles.tex
  critical_inflow.tex          chain_profiles.tex
  *.dat                     图源读取的数据
numerics/       产生表 1–3 的数字
  check_matching.py         表 1、表 2，并写 figures/profile_1.dat、profile_2.dat，
                            以及 arcsine.dat、four_state.dat
  check_critical_occupation.py  表 3（蒙特卡罗路径估计与标准误）
  check_four_state_threshold.m  MATLAB；四状态矩的独立核对
  arcsine.dat、four_state.dat   论文中所印的两张表
verification/   独立求解器与交叉核对
  fluxmatch.py              通量匹配求解器（最小二乘，ε 截断系统）
  run_tables.py             重算表 1、表 2 并与所印数值比对
  mc_mass.py                表 3 的蒙特卡罗
  verify_marginals.py       各模边际、Pr(I=2)=1/5、E[X]、Pr(X<0)、对数系数
  verify_profiles.py        核对 figures/profile_1.dat、profile_2.dat 与步长减半
```

## 2. 依赖

- Python 3 + **NumPy**（本机实测：Python 3.12 / NumPy 2.3.5）。
- 含 **pgfplots** 的 TeX 发行版（本机：TeX Live 2024），用于编译图。
- **MATLAB**（或 GNU Octave），仅 `numerics/check_four_state_threshold.m` 需要。

不需要其他包。

## 3. 复现步骤

**一律在本目录下运行。**

```bash
# 1) 图数据（thresholds.dat、inflow.dat、chain.dat）
python figures/compute_profiles.py

# 2) 表 1、表 2，以及两份全局剖面数据
python numerics/check_matching.py

# 3) 表 3：蒙特卡罗路径估计与标准误
python numerics/check_critical_occupation.py

# 4) 独立端点核对（MATLAB）
matlab -batch "addpath('numerics'); check_four_state_threshold"
```

作图（每个 `.tex` 自足；`plot_styles.tex` 按**本目录**相对路径读取）：

```bash
pdflatex -output-directory=figures figures/interior_classification.tex
pdflatex -output-directory=figures figures/endpoint_classification.tex
pdflatex -output-directory=figures figures/four_thresholds.tex
pdflatex -output-directory=figures figures/global_profiles.tex
pdflatex -output-directory=figures figures/critical_inflow.tex
pdflatex -output-directory=figures figures/chain_profiles.tex
```

## 4. 脚本 ↔ 论文图表

| 论文中的项 | 脚本 | 数据文件 |
|---|---|---|
| 表 1 —— 与反正弦律的比较（§5.4） | `numerics/check_matching.py` | `numerics/arcsine.dat` |
| 表 2 —— 四模态穿越通量匹配（§6） | `numerics/check_matching.py` | `numerics/four_state.dat` |
| 表 3 —— 模态 1、2 的联合质量（§6） | `numerics/check_critical_occupation.py` | 直接打印 |
| 图 1 —— `interior_classification` | `figures/interior_classification.tex` | 仅公式 |
| 图 2 —— `endpoint_classification` | `figures/endpoint_classification.tex` | 仅公式 |
| 图 3 —— `four_thresholds` | `figures/four_thresholds.tex` | `figures/thresholds.dat` ← `figures/compute_profiles.py` |
| 图 4 —— `global_profiles` | `figures/global_profiles.tex` | `figures/profile_1.dat`、`profile_2.dat` ← `numerics/check_matching.py` |
| 图 5 —— `critical_inflow` | `figures/critical_inflow.tex` | `figures/inflow.dat` ← `figures/compute_profiles.py` |
| 图 6 —— `chain_profiles` | `figures/chain_profiles.tex` | `figures/chain.dat` ← `figures/compute_profiles.py` |

## 5. 独立核对（`verification/`）

```bash
python verification/run_tables.py        # 表 1、表 2 与所印数值比对
python verification/mc_mass.py           # 表 3
python verification/verify_marginals.py  # §6 的全局量
python verification/verify_profiles.py   # 图 4 数据与步长减半
```

`fluxmatch.py` 用**另一条路线**解同一个匹配系统（对数坐标、RK4、最小二乘），只服务于这些交叉核对。

## 6. 说明

- **可复现性（实测）**：重跑 `figures/compute_profiles.py` 与 `numerics/check_matching.py`，
  五份 `figures/*.dat` 与两份 `numerics/*.dat` 全部**逐字节**复原为本目录现有文件。
- **耗时（实测，NumPy 2.3.5）**：`compute_profiles.py` 32 秒；`check_matching.py` 6 秒；
  `run_tables.py` 15 秒；`mc_mass.py` 91 秒；`verify_marginals.py` 6 秒；`verify_profiles.py` 10 秒。
- **§5.4 的步长减半陈述**出自 `numerics/check_matching.py`：
  两模态 $L^1$ 变化 ≤ 3.25·10⁻¹⁰（论文写 "at most 3.3·10⁻¹⁰"），
  四模态三个观测量变化 ≤ 2.57·10⁻¹¹（论文写 "at most 2.6·10⁻¹¹"）。
  `verification/verify_profiles.py` 用**另一套求解器**做同样的检验，故其数字与所印数字不必逐位相同。
- 蒙特卡罗设置：256 条路径，预烧期 100，观测时长 2000。默认种子在
  `numerics/check_critical_occupation.py`（**表 3 的产出代码**）里是 `20261121`，
  在 `verification/mc_mass.py` 里是 `20261205`。
- 所有数据文件均为带表头的纯文本。
