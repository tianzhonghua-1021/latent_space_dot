# Atlas 05｜冻结后的新材料验证

**外部结果没有给三角形方向新增支持：点估计和区间不能确立增益。** 主队列 13 个材料，13 个预先划定的外部化学簇。二维 Morgan 基线 R² 为 **-0.363**，加入冻结三角形方向后为 **-0.832**；配对 ΔR² **-0.469**，95% 组 bootstrap **[-2.250, +0.459]**。两者 MAE 分别 **1.434 / 1.416** log₁₀ Barrer。

## 这一次验证了什么

这是 **Chain 方向的外部迁移检验**。在 Bath 124 条记录上拟合一套只接受结构的二维 Morgan 基线。在同一基线上分别加 Atlas 03 锁定的 N3/N5 方向：40 项接触图三角形的 RBF 轴、相同列的线性轴、等列数 Betti RBF 轴、以及全 Chain RBF 轴。每个 Chain 候选只加一条训练出的分数，读出权重相同。正则只用 Bath 历史化学簇挑；不使用 Yang 外部标签做先验，不用外部渗透率去拟合截距、选模型、选材料或校准。在 Bath 的匹配结构-only 对照中，这套二维基线的平均严格组外 R² 为 0.249，三角形版为 0.177，本来就没有复现其在含光谱融合分支上的增益。因缺 FTIR，这不是把原五模态 R11 搬到外部，也不证明或推翻互补机制。

[锁定协议和代码](https://github.com/tianzhonghua-1021/latent_space_dot/tree/fea216968d93cd10788561b346c8786aa4dbd70f/polymer_direction_atlas/05_external_validation) 在外部标签揭开前已提交。随后生成冻结预测，SHA-256：`8f3dffffaf6bb1cce955f2439dcd2448905069111e9e5f7606234996514a289a`；这里只随结果保留聚合统计，不发布单材料标签、结构、预测或构象。

## 候选到主测试集

使用 [polyVERSE 实测气体传输表（固定版本）](https://github.com/Ramprasad-Group/polyVERSE/blob/478bb8b6eb399d9359fb5bfed3c894e5ed745045/Other/Gas_permeability_solubility_diffusivity/master_transport_2025_08_13.csv) 的 `p_exp_CO2`；其主要来源是 [Phan 等人的实验汇编](https://www.nature.com/articles/s41524-024-01373-9)，不是模拟。读取正值原始物理单位与 log 值互验后，把 log₁₀ cgs 渗透率加 10 转成 log₁₀ Barrer。目录中的条件字段不等于历史试验逐条配平；原表无逐行 DOI，不能宣称不同实验室级独立。

- 695 个实验属性行，按明确双端点、可组 N5、与完整 Bath 的精确/近邻重叠、与 Yang 的精确重叠剔除后，剩 **486** 个唯一 H 封端身份、**232** 个化学簇。以不看目标的确定性哈希选出 **60** 个不同簇的候选。
- 用训练原版 RDKit **2026.09.1** 与原 N3/N5 配方重新算构象。几何筛查与渗透率无关；**1** 个候选达到 N3 近邻排除阈值，**46** 个候选在任一链长达不到三个收敛构象（两项可重叠）。没有替换失败的候选。
- 按外部化学簇做 2,500 次固定预测的配对 bootstrap。外部 CO₂ 表是独立数据源，严格结构筛查降低了直接重复；并不能排除跨库引用同一实验室或部分学术文献这一潜在依赖。

## 结果与边界

| 模型 | R² | MAE (log₁₀ Barrer) | Spearman ρ |
|---|---:|---:|---:|
| Morgan 2D | -0.363 | 1.434 | 0.192 |
| + 三角形 RBF | -0.832 | 1.416 | 0.005 |
| + 同 40 列线性三角形 | -0.463 | 1.465 | 0.209 |
| + 40 列 Betti RBF | -0.141 | 1.293 | 0.654 |
| + 完整 Chain RBF | -0.218 | 1.283 | 0.258 |

改为至少 1 个收敛构象（n=13）：ΔR² -0.469 [-2.250, +0.459]。

只用起始重复单元筛查（n=14）：ΔR² -0.362 [-1.979, +0.744]。

三角形折外轴分数与二维基线实测残差的 Spearman ρ 为 +0.049，是描述性诊断。主证据仍是冻结预测误差，不以相关性替代增量。

### 覆盖失败与 N3-only 敏感性

N5 的可用覆盖是 **14/60**，N3 是 **39/60**。Bath 重复单元的重原子数中位数为 **9**，这批外部候选是 **37**；N5 能算出的外部材料中位数 **13**，没算出的为 **42.5**。覆盖丢失明显随结构大小变化，不能把 13 条主结果代表整个外部库，也不能把不能生成构象当作没有链几何信号。

另做了**看到主结果之后才启动的探索性诊断**：只用 N3 的 20 项三角形指标，仍只在 Bath 定参数，加入外部渗透率前冻结这套预测。在可用的 **38** 个材料上，加入后 R² **−0.700 → −0.527**，MAE **1.228 → 1.041**，ΔR² **+0.173** [−0.583, +0.925]。但在同一批有 N3/N5 的 **13** 个材料上，N3-only ΔR² 仍为 **−0.462** [−2.257, +0.691]。因此缩短链确实增加了覆盖，也有一个值得重测的趋势，但没有提供独立复现的证据，不能判断是链长本身改善了预测。

**Fine FTIR 仍未做外部验证。** [Bath 的光谱与渗透率档案](https://researchdata.bath.ac.uk/1709/) 就是发现集，不能当新材料。筛到的其他配对线索中，[PEBA 数据](https://zenodo.org/records/15195304) 是嵌段共聚物，[壳聚糖/PVA 文件](https://rodrick.uv.es/items/6e42af2c-4cb6-468f-92bc-6dde67459b68) 是交联共混膜，超出 Bath 均聚物建模口径；[呋喃基聚酰亚胺论文](https://www.mdpi.com/2073-4360/17/10/1362) 有膜光谱图和 CO₂ 实测表，但原始数据按需提供，不能把图读峰或数字化当作同级验证。另查的 [DAM4CO₂ 追加表](https://github.com/dam4co2/ML_polymeric_membranes/blob/2f6828b3a2ade75f1bdbeceea390aed07a03e7c2/data/new_membranes_SMILES.xlsx) 的 362 条 SMILES 均没有聚合端点标记，未用猜测的端点硬算 Chain。

现阶段需要另获取**同批膜的原始 ATR-FTIR、实测 CO₂ 渗透率、明确的双端重复单元、测试温度/气压和处理记录**。按多个化学家族配足样本，测 1500–1800 cm⁻¹ 剔除及三角形加回的组级差值。这才是联合方向的外部确认。

## 图与复现

- **a**：筛选漏斗从属性行到可评估材料；前后分母单位有别。
- **b**：同一只读 Bath 训练集上的严格组外校验。
- **c**：外部绝对性能与边际区间。
- **d**：主图，冻结加回对同一个二维基线的配对 ΔR²。
- **e**：按结构域分段的外部 MAE。
- **f**：预先指定资格敏感性，外加标明为探索性的 N3-only 两个对照。

实验代码分 `screen → generate → predict → evaluate`。只在末步读取外部目标。以工作仓库根目录运行，把 `$SRC` 设为只读的 Bath 源，`$POLY` 设为上面链接的 polyVERSE CSV，`$YANG` 设为[原始 Yang CSV](https://github.com/jsunn-y/PolymerGasMembraneML/blob/30981d71e1e3f12a057e009cd79f119bc659c7f5/datasets/datasetA_imputed_all.csv)。使用工作依赖并将 RDKit 替换为 2026.09.1。工作临时文件含单材料特征/预测，不上传。

```bash
D=polymer_direction_atlas/05_external_validation
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$D/test_experiment.py" "$SRC"
python "$D/experiment.py" screen --source "$SRC" --polyverse "$POLY" --yang "$YANG" --out /tmp/atlas05_cohort.json
python "$D/experiment.py" generate --source "$SRC" --cohort /tmp/atlas05_cohort.json --jobs 8 --out /tmp/atlas05_chains.json
python "$D/experiment.py" predict --source "$SRC" --cohort /tmp/atlas05_cohort.json --descriptors /tmp/atlas05_chains.json --out /tmp/atlas05_frozen.json
python "$D/experiment.py" evaluate --source "$SRC" --polyverse "$POLY" --cohort /tmp/atlas05_cohort.json --descriptors /tmp/atlas05_chains.json --predictions /tmp/atlas05_frozen.json --out "$D/panel_data.json"
python "$D/short_chain_diagnostic.py" --source "$SRC" --polyverse "$POLY" --cohort /tmp/atlas05_cohort.json --descriptors /tmp/atlas05_chains.json --predictions /tmp/atlas05_frozen.json --frozen-short /tmp/atlas05_frozen_short.json --out "$D/panel_data.json"
python "$D/figures.py"
```

[结果图](evaluation.png) · [聚合重绘数据](panel_data.json) · [协议](PROTOCOL.md)
