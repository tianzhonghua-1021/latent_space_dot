# 第五轮：多气体结构相似度与最佳模型的压力测试

**没有可信过线。** 第三轮固定模型平均外折 R² 仍约 **0.639（聚合物分组）/ 0.596（化学成簇留出）**。各实验复现了相同的第三轮折外预测，而不是对比两套不同划分。

| 同一组五个划分 | 聚合物组 R² | 化学簇 R² |
|---|---:|---:|
| 锁定第三轮 | 0.6394 | 0.5962 |
| 加多气体监督结构核 | 0.6372 | 0.5916 |
| 加原始结构核对照 | 0.6398 | 0.5963 |
| 加对 FTIR 峰方向翻转不敏感的核 | 0.6395 | 0.5960 |

多气体结构核相对第三轮的配对 ΔR² 90% 区间是 **[−0.00555, +0.00244] / [−0.00957, +0.00205]**；原始结构核的微小变动也都跨零。不把第 4 位小数当改进。

## 做法

从 [PolyVERSE 实测气体输运数据](https://github.com/Ramprasad-Group/polyVERSE/blob/478bb8b6eb399d9359fb5bfed3c894e5ed745045/Other/Gas_permeability_solubility_diffusivity/master_transport_2025_08_13.csv) 去掉与 Bath 重复或 Morgan 相似度 ≥0.70 的结构，剩 **663 个结构 / 321 个外部化学簇**。训练 He、H₂、O₂、N₂、CH₄、CO₂ 六个回归头，每个只对有实测标签的行拟合。标准化和投影在**外部**整簇留出的预测上确定，不用 Bath 的标签或统计量。测试线性六维核、前三轴非线性核、去掉共有方向后的非线性核；原始化学量与指纹为对照。把各候选加到完整 FTIR+Chain 分支，能否进集成仅在 Bath 内层折决定。预测 Bath 样品时不需要它们的实测气体标签。外部化学簇留出的单任务 R² 为 **0.755–0.833**，但六个预测头的第一主轴占 **94.8%** 方差，且六种气体同向；它们在本设置下大部分重复地描述相同的输运趋势，未提供足够的新增信息。这并不证明其他多任务策略上限只有这些分数。

谱形对照用 700–3900 cm⁻¹ 的归一化点积；平方后同一条谱翻转峰方向不改变相似度。也试了导数的平方相关、导数绝对值与带符号对照。没有把“可能混用透射和吸光”当成已证实的数据问题。

## 第三轮的压力测试

- **完整删掉 PVA 分组并重训**（不是删掉预测不准的点后重算）：平均 R² 约 **0.500 / 0.509**。删组也改变 R² 分母，不能和全队列分数直接当作同一个任务比较。
- **误差预算**：在原 124 项的当前预测上，把最极端 PVA 的残差假设为零而不改变其他预测，均值也只有约 **0.673 / 0.634**。这只是单点误差预算，不是任何模型的成绩，也不是模型上限。
- **单独留组校准**：划分 981 的 90% 名义区间覆盖 **93.1%** 的整组，区间中位全宽 **2.69 log₁₀(Barrer)**，低支撑组 MAE **0.709**。校准模型训练样本少于全训练折点预测，不能把这组覆盖率移植到新化学家族。

[本轮证据图](evaluation.png)：**a** 是是否涨分的主图，**b** 解释外部头为何冗余，**c** 是 PVA 真重训，**d** 是区间宽度和覆盖率。图 a 的第三轮比较是完整组集；c/d 是两个不同任务下的压力测试，不要当成过线指标。

[模型和测试方法总览](../round3/METHODS_AND_FIGURES.zh.md) · [多气体结构核](transport_geometry_results.json) · [光谱核](orientation_kernel_results.json) · [校准与重训](round3_stress_results.json) · [重绘数据](panel_data.json)

继续的优先级：先针对外部测量的跨论文差异做重训，并对条件明确的数据单独检查。Yang 排重后 285 条实测记录只有 76 条（35 个结构）明确记录温度，不能把缺失值假装都是同一条件。并行核查新的 FTIR/CO₂ 配对资料是否能做独立的跨化学家族验证；例如 [Shin et al. 的交联膜资料](https://doi.org/10.1038/s41467-025-62372-y)同时有谱和渗透率描述，但有特殊工艺和很少的骨架，不应先当大样本独立 R²。

## Reproduce

Use the same read-only source revision and dependency setup as [Round 3](../round3/README.md). Prepare Yang at cutoff 0.70 with [Round 2](../round2/README.md) and download the pinned PolyVERSE data above. Do not copy raw experimental tables into this repo.

```sh
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python round5/transport_geometry.py --source ../source_latent --external /path/Yang70.csv --polyverse /path/master_transport_2025_08_13.csv
python round5/orientation_kernel.py --source ../source_latent --external /path/Yang70.csv
python round5/round3_stress.py --source ../source_latent --external /path/Yang70.csv
python round5/figures.py
```
