# Bath CO₂｜Polymer Direction Atlas 可复现包

**我们要验证的是：模型在没见过的 Bath 化学簇上，沿哪些方向预测 CO₂ 渗透率？这些方向能否拆到实测光谱和可计算的短链构象？**

预测模型的训练和测试只用 Bath，不加载 Yang、PolyVERSE 或 Tg 队列。预训练 Polymer 嵌入和 N1/N3/N5 构象描述符来自锁定的历史特征快照；本包不重新训练编码器、不重新采样构象。Full FTIR、Fine FTIR、RDKit 以及 CO₂ 的对数目标直接从原 CSV 重算并校验。随后所有性质方向、消融和模型分数都重新拟合，不从旧 JSON 抄预测。两套严格划分用的是同一批数据；结论仅限 Bath 的化学簇留出，不等同独立外测。

## 开始运行

把整个 ZIP 解压到一个新目录，在含 `run_all.py` 的目录打开 PowerShell：

```powershell
conda activate polybench26_spec
python --version
python .\run_all.py
```

支持 64 位 Python 3.11 或 3.12。已有准确版本的依赖就直接复用；否则由项目创建隔离环境，不改 Conda。**首次安装依赖需要访问 PyPI，安装后可离线**。不需要 Git、GPU、原仓库或其他数据文件。可以在带中文或空格的路径解压。Atlas 04 多分支并行；内存不足用 `python .\run_all.py --jobs 1`。如果不许自动安装，使用 `--no-install`（需预装 `requirements.txt` 的版本）。需要从断点重跑时，例如 `python .\run_all.py --only 03 04 08 09`。

- `outputs/raw/raw_replay.json`：原 CSV 重算后的验证。
- `outputs/legacy/legacy.json` 与 `legacy.png`：选入的 4/5_latent 对照。
- `atlas01/` 至 `atlas04/`、`atlas08/`、`atlas09/`：每组模型测试一个 JSON、一张 PNG。
- `reference/metrics.json`：锁定的参考数字。跑全套会自动对照，也可手动 `python .\compare_results.py`。容差默认 5×10⁻⁵，核对的是主要数值，不要求 PNG 字体和像素完全一致。

## 数据放在哪

`_atlas_core/_inputs/bath/2_spec_stage1_reproduction/` 保留了固定源里的原始文件名：
- `sources/ftir_prior/data/*.csv`：860 个光谱文件；按字节去重为 858 个。每个文件两列：波数与吸光值。
- `data/bath1709/graphs.csv`：实际入模用的谱 ID → Bath Item 对照；`sources/ftir_prior/graphs.csv` 是历史源映射，两者不同，不能互换。
- `data/bath1709/Dataset.csv`：204 个 Item 的材料和性质表。按映射及正值 CO₂ 可用 129 个 Item；本文五模态共同队列是 124 个 Item、116 个规范重复单元、88 个 Morgan 化学簇。
- `5_latent_1a_outputs/` 和 `5_latent_3a_outputs/`：锁定的输入特征快照（包括已计算的 Chain 与冻结 Polymer 嵌入）；模型不会读取旧性质预测。原始 Bath 文件和快照只随私发 ZIP 交付，GitHub 目录仅放代码、汇总数据和图。
- 来源：[Bath 数据归档](https://doi.org/10.15125/BATH-01709)、[FTIR 历史来源](https://researchdata.bath.ac.uk/1571/)、[原始项目固定版本](https://github.com/tianzhonghua-1021/latent_space_tmp/tree/41a4f0f0be81e208abc978e8ede9af6dfb2fbdb6)。`manifest.json` 检查文件的 SHA-256；CSV 保留此 Git 快照的字节，历史 Windows 元数据的换行差异已在审计中显式处理。

## 主线：按什么顺序看

1. **原始数据检查与 4/5_latent 对照。** 从原谱重算；再问每种特征单独能走哪条方向、结构能找回哪些实测波数、相近距离不同朝向是否对应实测差异。精选实验是同一队列的新复跑，不把旧分折分数当新结果。见 [legacy 中文说明](legacy/README.zh.md)。
2. **Atlas 01｜先联合还是先各自找轴。** 两条路线保留相同轴数，看未见化学簇上哪种预测更好。
3. **Atlas 02｜拿掉一种输入，其他输入能补回来吗？** 区分原模型是否使用、删除重训是否掉分、残余输入能否重建得分。
4. **Atlas 03｜拆回能测到或算出来的特征。** 找候选波段、峰形和短链三角图统计，做等规模负对照。
5. **Atlas 04｜找模型瓶颈。** 比较特征维数、模型复杂度、训练数量和距训练结构有多远，区分过拟合和覆盖不足。
6. **Atlas 08｜联合模型如何改写单模态方向。** 在固定正则下核对分解式，并看改变方向的量是否能改善真实折外误差。
7. **Atlas 09｜在整个 R11 做删除和加回。** 不是修改一条支路；所有用到该模态的路径都重训。用三角形、同列数的 Betti 和缺失掩码互作对照。

05–07 涉及外部数据或另一性质，按本次 Bath-only 范围不进包。这里的数值与用过 Yang 先验的历史 Atlas 分开比较。报告用的同组和化学距离范围由数据决定，不能从同一队列的重复划分推出新数据泛化。

## 每个代码文件是什么

| 代码 | 大白话 |
|---|---|
| `run_all.py` | 从头跑全套或指定几步，先验证数据与依赖。 |
| `compare_results.py` | 对照本机新跑的 JSON 和参考数字，显示哪个实验差到哪里。 |
| `raw/raw_replay.py` | 重新读每条原始谱、映射和 CO₂ 表，重做全谱、Fine 与分子描述符并验证一致性。 |
| `raw/spectral_methods.py` | 从原版 5_latent 1a/3a 抽出的插值、聚合、峰形和 RDKit 算法。 |
| `legacy/run.py` | 按原 4/5_latent 思路检验单模态性质轴、结构回译光谱及同距离角度。 |
| `legacy/test_run.py` | 用小数据检查方向、核计算、角度配对有没有写错。 |
| `atlas01.py` / `atlas02.py` / `atlas03.py` / `atlas04.py` / `atlas08.py` / `atlas09.py` | 各自运行上面同编号的实验，可单跑；加 `--plot-only` 用已生成的 JSON 重画。 |

以下位于 `_atlas_core/`，由入口调用，不用逐个手动执行：

| 代码 | 大白话 |
|---|---|
| `runner.py` | 检查数据指纹、准备 Python 依赖、运行每一步并写独立结果。 |
| `data.py` | 从快照按 Item 对齐五块特征和 CO₂，把近似结构归到同一组。 |
| `benchmark.py` | 只用训练折学习标准化和缺失填充，并生成 Ridge/核模型的输入。 |
| `audits.py` | 把过去的 Model A/B 加载进来，对照测分。 |
| `extension.py` | 公用的特征扩展和旧版评估工具，主要作为依赖。 |
| `reliability.py` | 公用的误差和折外统计工具。 |
| `round11_latent_directions/directions.py` | 提取性质相关方向，处理全谱和精细谱的分量。 |
| `round11_latent_directions/fixed_directions.py` | 冻结 R11 分支配方，组织全谱轴和 Fine 尾部。 |
| `round3/weighted_fusion.py` | 组织各核、各候选模型，按训练组折误差选择正则和融合权重。 |
| `round2/residual_axes.py` | 从旧基线没预测好的部分再找一根补充轴。 |
| `round2/confirm_transfer.py` | 历史共享的折与参数定义；本次不执行它的外部先验测试。 |
| `round2/prepare_external.py` | 老代码的输入指纹定义和辅助函数；保留为导入依赖，不运行外部准备。 |
| `round2/transfer_prior.py` | 老代码的基础核预测接口；本包给先验传全零，不访问 Yang。 |
| `round6/paper_transfer.py` | 老版复现工具提供共用函数；本次不运行其外部实验。 |
| `_inputs/bath/4_latent_19a_property_learnability_audit.py` | 历史 Model A/B 的谱和构象预处理。 |
| `_inputs/bath/4_latent_19b_full_spectrum_conditional_learnability.py` | 组装全谱及不同波段的核矩阵。 |
| `_inputs/bath/4_latent_19g_kernel_latent_space_interpretation.py` | 构造非线性核及历史核回投辅助函数。 |
| `_inputs/bath/4_latent_19h_overfitting_audit_and_ftir_landscape.py` | 固定历史线性全谱加权＋RBF Chain 的 Model A/B 对照。 |
| `polymer_direction_atlas/{01,02,03,04,08,09}_*/experiment.py` | 各对应编号模型实验本体，任务分别写在上面的主线列表。 |
| `polymer_direction_atlas/{01,02,03,04,08,09}_*/figures.py` | 读取对应模型的聚合 JSON 出图，不重训。 |
| `polymer_direction_atlas/{01,02,03,08,09}_*/test_experiment.py` | 小型数值测试：比较轴、模态加回、回译、条件分解和全路径消融的计算是否一致。 |
| `polymer_direction_atlas/04_*/test_diagnostics.py` | 检查归一化、核和留出读出的计算。 |
| `polymer_direction_atlas/04_*/readout_stress.py` | 额外测试树、稳健回归等不同的读出方式。 |
| `polymer_direction_atlas/04_*/coverage_check.py` | 固定外测化学簇，检查训练量、覆盖和误差。 |
| `polymer_direction_atlas/04_*/merge_runs.py` | 合并 04 的不同分折和辅助测试。 |

## GitHub 对照

工作仓库 `bath_only_reproduction/` 下的 `results/` 保留本次 Python 3.11.18 对照结果。GitHub 不重复存放私发 ZIP 内的原始数据和特征快照。请以本目录的新结果为准，不和旧杨先验实验直接混读。

**环境边界：**Windows 的 `polybench26_spec` 未连接；端到端验收用同版本 Python 3.11.18 的干净 Linux 目录，Windows x64 的锁定依赖 wheel 已实际下载验证。不能把它写成 Windows/Conda 实机验收。
