# 外部实验数据审计：只能作为训练迁移，不能当五模态独立验证

**结论。** 找到两套可用的、明确为实验 CO₂ 渗透率的数据，但都没有与每个测量记录独立配对的原始 FTIR。经过针对整个 Bath 表格的结构/名称筛查，Yang 可提供 **167 条带连接点的结构标签**；统一去除连接点后，Yang 与 Dryad 可提供 **607 条不同的 capped 分子图标签**。这两个数是可用的训练样本量，不是独立验证样本量。报告阶段不使用外部标注为 Bath 阈值选择、预测区间校准或最终测试赋分。

## 原始来源、单位和测量口径

| 来源 | 实测 CO₂ 审计 | 权利和版本 |
|---|---|---|
| [Yang et al., Science Advances](https://doi.org/10.1126/sciadv.abn9545)；[CaltechDATA](https://doi.org/10.22002/D1.20048)；[作者仓库文件](https://github.com/jsunn-y/PolymerGasMembraneML/blob/30981d71e1e3f12a057e009cd79f119bc659c7f5/datasets/datasetA_imputed_all.csv) | 778 行中 482 行原始 `CO2>0`，252 个规范结构，135 条文献字符串，23 种测量条件字符串。 PoLyInfo 和 Membrane Society of Australasia 来源；同一结构、同文献可有多条测量。用 `log10(CO2)`（Barrer）重算，与原始 `log10_CO2` 最大差 1.46×10⁻⁷；禁止使用 Bayesian/ETree 填补列或合成筛选库 B/C/D。 | CaltechDATA 记录 v1.0，馆藏 API 权利字段 `cc-zero`。压缩包原始条目与作者仓库该提交逐字节相同；条目 SHA-256 `496df857061e09dcaee50c1aaeae931635cc53fe631ae1e040035569df0195b8`。作者仓库许可证另列。 |
| [Shastry et al., J. Membr. Sci.](https://doi.org/10.1016/j.memsci.2024.122563)；[Dryad](https://doi.org/10.5061/dryad.5x69p8dbm)；[作者稿](https://www.osti.gov/pages/servlets/purl/2338112) | 归档表 999 行（含空行）；808 行填写 CO₂，其中 807 个有限正值，601 个去除立体标签的分子图，全部有可解析的引文编号（248 种）。按作者稿 Materials and Methods，目标为原始 Barrer 的 `log10`。出版模型的数据量 605 不能替换自归档审核数。原始表全部 SMILES 没有 `*`；是本库定义的 monomer 表示，不知道聚合连接点。测量温度缺失 35 行、压力缺失 241 行，缺失条件未自行填补，文中也说明没有在模型中拟合这些条件。 | Dryad 版本 281147，API 许可证 CC0 1.0。完整 [公开归档 ZIP](https://datadryad.org/api/v2/versions/281147/download) 可读；记录文件 SHA-256 `6a5afa49c822b47fd6044e1d4662c80362fdc030daf343c99479daeb6de205e2`，引文表 SHA-256 `338ede497175e89f92dfcdd30088dddf39d3313578264846fffb5b902ed4e8b1`。 |

Yang 的 CaltechDATA 另有 `blindset_imputed.csv`。其 73 条原始正值 PCO₂ 样本来自文献，47 条通过本次单片段且可去除连接点的规则；这 47 条未匹配到 Bath 的规范结构，且在保留/去除连接点的两种 Morgan 比较中均低于 0.70。但它仍没有 FTIR，且双方原始测量记录是否重叠无法证明，不算五模态独立验证集。可在未来作为**冻结的结构模型**的另一个探索性基准，但训练时须先排除整个 blindset 的结构和论文。

## 如何切断明显的重叠

1. 对 Bath 的 204 条元数据逐条读入原始 SMILES，另加已审计的链 canonical proxy；其中 196 个 Item 有可比较结构，包含当前模型的全部 124 个 Items。比较时移除原子映射、重置 dummy 同位素，报告保留和去除立体标记这两种 exact canonical 匹配。名称匹配做小写、去符号和逗号别名归一化，作为保守的额外剔除；它不是可靠的唯一化学 ID。
2. Yang 与 Bath 比较时保留聚合连接点。Yang 数据 116 行（33 结构）具有 exact isomeric key，123 行（34 结构）具有 exact non-isomeric key，127 行（62 结构）命中名称规则；三组有交集。剔除 exact non-isomeric 或名称相符，再剔除 Morgan 半径 2、2048-bit、非手性 Tanimoto **≥0.70** 的模型外关联结构。剩 285 行、167 结构、93 条引用字符串。0.85 或 0.90 都保留 170 结构；0.60 保留 164。0.70 是保守的相似度筛查，不是等价结构的数学证明。
3. Dryad 无连接点。在此路线上，Bath 和 Yang 中的 dummy 同时移除后重算隐式 H，再比较去立体标记的 capped 规范结构和 Morgan 指纹，不使用其全套有连接点的结构编码器。Dryad 有 63 行/32 个 capped 结构命中 Bath exact key，39 行/30 结构命中名称规则。相同 0.70 门槛下 Dryad 保留 687 行、533 结构、211 条引文；Yang 同时要求带连接点和 capped 两种相似度低于 0.70，剩 156 个 capped 结构。两个来源具有 82 个共享 capped 结构，合并后 607 个。
4. 每个来源先按“结构、引文”在 log10 单位取中位数，再按结构取中位数，最后对重叠结构的来源中位数等权合并。因此不会将重复测量或两次收录当成独立训练样本；这也可能压平温度、压力、制膜与形貌效应。迁移模型须与不使用外部标签的同 fold 对照对比，Bath 外层测试标签不参与迁移权重、KRR 带宽或校准。

**独立配对数据搜索。** [Bath 公开归档](https://doi.org/10.15125/BATH-01709) 正是现用来源，不能再次当验证集。另找到有实验 CO₂ 和 ATR-/nano-FTIR 的 [David et al. 数据](https://zenodo.org/records/15195304)；[实验论文](https://doi.org/10.1016/j.memsci.2024.123001)研究同一个 PEBAX RNEW 嵌段共聚物的不同工艺、退火与测量条件，并非未见均聚物面板。相近尺度的 ATR-FTIR 未解释挤出样品的渗透率减半，独立 nano-FTIR 支持表面结晶层差异。可作为“工艺/形貌遗漏使谱—性质映射失效”的化学例证，不能提供五模态的独立 R²。

**未解决。** Bath 表没有可逐行追查的来源论文、条件或测量 ID；两套外部数据则主要是数十年文献再整理，可能收录同一真实测量。不同聚合重复周期、近似但非同一连接点、Bath 命名或 SMILES proxy 错配都可能漏检，亦有 8 个 Bath 条目不能结构比对。粗略名称匹配和相似度筛查可降低风险，不能宣称完全无泄漏或具有文献独立性。超高渗透率、杂化或特殊拓扑聚合物条件可能与 Bath 测量域不同；应把迁移表现按相似度和外推域报告，不能仅凭较大的外部训练集假定泛化更好。工作存储中的原始表、逐行标签和派生训练 CSV 不入仓；只保存来源、审计方法和汇总计数。

另两套结构数据没有当作独立来源：[DAM4CO2 的归档工作表](https://github.com/DAM4CO2/ML_polymeric_membranes/blob/main/data/JMS_2024_TC.csv)与 Dryad 各有 789 个正值（原始 SMILES 字符串、渗透率四舍五入至七位小数）独特键，786 个完全相同；[Phan 数据的 GC-MPNN SI 索引](https://github.com/mukherjee07/gc_mpnn/blob/df7ac657b644ea851707f7504643db2aabbecc9f/data/SI_dataset_mapping.csv)核到了 697 条 CO₂ 测量值，其中 644 条被镜像项目实际使用，原值换成 log10 Barrer 需加 10。后者没有配对 FTIR，且镜像带 CC BY-NC-ND 4.0 条款，未加入默认训练集或分发任何派生标签。
