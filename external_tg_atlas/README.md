# Bath Atlas 能否解释外部聚合物的玻璃化温度？

Bath 问的是“模型沿哪些方向预测 CO₂ 渗透率”。这里换掉材料、红外来源和预测目标，问同样的方法能不能解释 **实测 DSC 玻璃化温度（Tg）**。不拿 Bath 的渗透率拟合模型，不搬 Bath 的已学方向，也不要求某个峰、某个描述符的权重跨性质一致。比较的是：联合建方向有没有用，删信息后是不是能从其他视图补回来，能不能指回测到的光谱或算出来的链构象，以及这些判断是否撑得过换一批结构和换实验来源。

## 五个视图是怎么做的

| 视图 | 输入 → 输出 | 如何对齐原流程 |
| --- | --- | --- |
| 全谱 FTIR | 原始数值波数与强度 → 714 点 | 主测试沿用 Bath 原来的 714 个坐标，约 377–4403 cm⁻¹。外部仪器没有测到的边缘记缺失，不延长曲线；外部共同波段 650–3850 cm⁻¹ 重排 714 点另做对照。 |
| Fine FTIR | 原始谱，不先压成 714 点 → 10 段 × 9 特征 | 保留原版端点基线规则、峰高、峰面积、质心、半峰宽等；峰不可靠或窗口不完整不硬填。 |
| RDKit | 两端有连接位点的重复单元 → 10 个描述符 | 原 Stage 1a 实现，包括分子量、氢键供受体、TPSA、环、重原子等。 |
| Pretrained Polymer | 同一个重复单元，经索引化连接位点转成词序列 → 128 个数 | 原版 `weight/1r_a_polymer_encoder.pt`，用 SHA-256 检查，冻结权重；不微调，不用外部 Tg 训练编码器。 |
| Chain | 重复单元接成 N = 1、3、5 的封端短链 → 291 个数 | 原 17a–d / Stage 1a：ETKDGv3、MMFF94 或 UFF、重试、只用收敛的构象。81 个几何描述符、210 个接触与拓扑描述符。某个长度不收敛，不拿别的长度代替。 |

```ini
FTIR_full = interpolate(native_spectrum, Bath_wavenumbers[714], extrapolate=False)
Fine_FTIR = concatenate(original_peak_features(native_spectrum, band) for band in Bath_bands)
Chain = concatenate(geometry_N1, geometry_N3, geometry_N5, topology_N1, topology_N3, topology_N5)
```

### 名称怎样变成结构

优先使用来源已经给出并核实的重复单元。未给 SMILES 的线性材料，可从原文明确的单体和连接位置构造。例：ODPA 与 BIS P 两端形成两个酰亚胺环；给重复单元标出两个连接位点，并用 RDKit 检查成键价、单片段、两个单键端点、四个酰亚胺羰基，以及分子式等于两种单体之和减去两分子水。具体结构、原文证据和校验写在 [structure_overrides.json](structure_overrides.json)；代码见 [curate_structures.py](curate_structures.py)。

一个材料的单体都知道，不代表知道交联网络或统计共聚物到底按什么次序连接。无唯一定义时保留原始身份和能验证的单体结构，但不把单体拼成假的规则链。此类材料可用于较大的 FTIR/Tg 对照，不能借出一组“真实 Chain”去扩大五视图样本。

### 怎么考试

- 五视图主实验只使用同一材料同时有数值 FTIR、实测 DSC Tg、可信的重复单元和至少一个可用短链特征的条目，各模型使用相同材料和分组。Tg 用 K，误差以 K 计；不拼进 DMA 的 Tg 或熔点。
- 主分组沿用 Bath 的规则：对重复单元用 Morgan 指纹，Tanimoto ≥ 0.70 的近邻并成组，同组不跨训练与测试。另把整篇研究成组留作测试，检查同一实验室的仪器、制备和 DSC 条件是否让结果看着过好。五次随机分组不是五倍样本量。
- 缺失列筛选、补值、标准化、模型选择和性质方向均从当前训练部分获得。Bath R11 的预设窗口和权重只作为固定参考配方，不解释为 Tg 的最佳窗口；另设不借权重的宽样本光谱对照。
- 只用允许此处公开分析的光谱；已有原文件链接、但标注不公开派生数据的记录，不进公开结果。仍记录其身份，不自行把局部谱当全谱。

| Atlas | 在外部 Tg 里重新问什么？ |
| --- | --- |
| 01 联合与分开 | 同样只留 1、3、5 等相同数量的坐标，在五种表征拼一起后学方向，是否胜过先分别学方向再拼？ |
| 02 删掉再训练 | 删一块但不给其他块重学，和删掉后重新训练，损失有多大差别？ |
| 03 映回原始特征 | 哪一类实测峰形或计算链特征可以替代被删的部分？预测优势是否只是缺失模式？ |
| 04 容量与适用范围 | 换线性/非线性模型或加训练材料，结果是被坐标压缩、模型容量限制，还是碰到新材料就失效？ |
| 08 联合方向分解 | 固定 Ridge 正则强度，把联合方向拆回每块，自身单独训练方向能不能解释联合后发生的变化？ |
| 09 整条路径删加 | 把所有 Chain 入口都去掉，只把 N=3/5 短链接触三角形放回来，是否优于不加链？再和同宽的 Betti、缺失模式对照。 |

另做两项对照。较大的样本只用全谱或 Fine FTIR 做按来源留出的 Tg 预测；在五视图样本中，另用 RDKit、预训练向量和 Chain 去预测被留出的**光谱**，不看 Tg，以区分“能重构光谱”与“有助于预测性质”。

## 复现

在工作仓库根目录运行。外部数据与 Bath 复现包分别来自相邻的 `polymer_ftir_100_external` 与 `bath_latent_reproduction`。Stage 1a 原脚本和原权重从用户已有的只读源仓库提供，不把权重重复上传。

```powershell
python -m pip install -r external_tg_atlas/requirements.txt
python external_tg_atlas/curate_structures.py
python external_tg_atlas/prepare_features.py --catalog polymer_ftir_100_external --bath-reference bath_latent_reproduction/Bath/5_latent_1a_outputs/5_latent_1a_data_space_audit.json --stage1 "<原项目>/5_latent_1a_data_space_audit.py" --checkpoint "<原项目>/weight/1r_a_polymer_encoder.pt" --jobs 4
python external_tg_atlas/run_atlas.py --bath-package bath_latent_reproduction --split chemistry
python external_tg_atlas/run_atlas.py --bath-package bath_latent_reproduction --split source
python external_tg_atlas/run_atlas.py --bath-package bath_latent_reproduction --split chemistry_alt
python external_tg_atlas/run_atlas.py --bath-package bath_latent_reproduction --split chemistry --grid common714
python external_tg_atlas/spectral_baseline.py --bath-package bath_latent_reproduction
python external_tg_atlas/spectral_backmapping.py --bath-package bath_latent_reproduction
python external_tg_atlas/monomer_sensitivity.py --bath-package bath_latent_reproduction --stage1 "<原项目>/5_latent_1a_data_space_audit.py" --checkpoint "<原项目>/weight/1r_a_polymer_encoder.pt"
python external_tg_atlas/bundle_results.py
Get-ChildItem external_tg_atlas/atlas_results -Directory | ForEach-Object { Get-ChildItem $_.FullName -Filter *.json | ForEach-Object { python external_tg_atlas/render_atlas.py $_.FullName } }
```

构象计算会缓存每种材料，可重复运行。没有通过检查的测试会显式报错，不把错误当成阴性结果。

## 结果：有些判断能迁移，但“联合方向更好”不是普遍规律

冻结的外部库版本为 256f57c4aa80e6350fd02a1940fc2772fb7a4a0c。76 条有 DSC Tg，67 条满足严格结构口径。排除 9 条不公开派生光谱的记录后，光谱大样本测试用了 **58 种材料、29 个研究来源**；五视图主测试用了 **27 种材料、16 个化学结构组、13 个研究来源**。原版编码器完成 27/27，其中两种材料各出现一个词表外符号，沿用原版未知词规则。27 种材料的 N=1、N=3 均有至少 3 个收敛构象；N=5 有 23/27。不能把 58 或 67 当成五视图样本量。[逐条入选和结构证据](atlas_results/cohort.csv) · [特征和构象核验](atlas_results/feature_audit.json)

### 一致：有助于预测性质，不等于能还原实测光谱

用同一批留出材料直接重构 FTIR，外部 RDKit、预训练 Polymer、Chain 以及它们的组合，$Q^2$ 都约为 0：基本不比训练集平均谱好（[回谱结果](atlas_results/spectral_backmapping/spectral_backmapping.json)，图 A、B）。但在 Atlas 02，把 Polymer 去掉再拟合，Tg 的 $R^2$ 点估计在化学留出从 0.555 降到 0.282，来源留出从 0.712 降到 0.409。多重比较后的区间均跨零，不能把降幅当成稳定的总体效应。37 种材料的单体代理对照中，结构模型的 $R^2$ 点估计是 0.605，也没有因此证明它能还原光谱。与 Bath 一致的是**预测和回谱需要分开检验**，不是哪种结构表征最强。

### 部分一致：只留一维和留五维，答案不同

| Atlas 01，同样的坐标数，单独比较这些坐标 | Bath CO₂，化学组留出 | 外部 Tg，化学组留出 | 外部 Tg，研究来源留出 |
| --- | ---: | ---: | ---: |
| 1 维：联合 Ridge 方向 / 分开后选 1 条 | 0.504 / 0.331 | 0.447 / −0.087 | 0.607 / 0.157 |
| 5 维：联合学 5 条 / 分开后选 5 条 | 0.442 / 0.285 | 0.452 / 0.718 | 0.589 / 0.845 |

只给一个坐标时，联合学习在两边都比从单一视角选一条强。但若允许先分别提取 5 条再合成 1 条，外部化学留出是 **0.554**，高于直接联合的 0.447。到了 5 个坐标，外部数据的结果**反过来**：分开后再拼更好。化学留出中，联合减分开是 −0.266（组重采样 95% 区间 −1.457 至 −0.008）；换划分种子、换共同波段、按来源留出，都保持负号（[Atlas 01](atlas_results/atlas01/atlas01.json)，图 A、B）。这一反转值得追踪，但目标、样本构成和测量来源同时变了，不能归因于 Tg 本身。

### 一致：复杂模型不一定更好，离训练材料远的样品更容易出错

Atlas 04 的五视图完整线性模型 $R^2=0.443$，可加 RBF 为 0.120，联合 RBF 为 0.429；按来源留出，联合 RBF 0.581 与线性 0.576 接近。和 Bath 一样，加非线性没有稳定解决外推。外部 Atlas 02 全五视图模型中，最远四分之一平均误差约 **109 K**，最近四分之一约 **33 K**，三个 Tg 极端材料占约 **57%** 的总平方误差（[Atlas 04](atlas_results/atlas04/atlas04.json)，图 C 和 JSON 的 AD.error.atlas02）。

58 种的大样本中，按来源留出，原始强度的线性全谱 $R^2=-0.241$；对每条谱分别做尺度归一后是 **0.353**（MAE **58.9 K**），改用共同波段 714 点为 **0.361**。后两者的绝对 $R^2$ 区间仍跨零，不能称为稳健的跨来源预测。加入 Fine 没有稳定提升（[光谱对照](atlas_results/spectral_baseline/spectral_baseline.json)，图 A、B）。

### 没有复现：Bath 的固定配方和短链三角形的优势

保留 Bath R11 参考配方、只用外部 Tg 重学，化学留出 $R^2=-1.777$，来源留出 −9.090。**并非所有五视图模型都失效**：同一批材料中，Atlas 02 的五视图重训方案是 0.555 / 0.712，Atlas 08 的可加 Ridge 是 0.443 / 0.576，都不是 R11。只加回短链接触三角形，相对不加 Chain 的收益在换来源、换化学划分或换共同波段时变号，校正多项比较后的区间跨零。Atlas 03 的化学留出中，三角形和只加“哪些特征算不出来”的标记几乎一样（0.604 / 0.602）。因此没有复现三角形提供稳定额外信息。

Atlas 08 的代数分解仍成立，数值误差约 $10^{-12}$ K。联合后方向仍会变，但哪一块转得多与 Bath 不同，Fine 和 Chain 的增量也不稳定。这说明**同一套测试可以用**，不等于两种性质背后是同一机制。

### Atlas 图和可核对的原始结果

每项一个总 PNG 和一个 JSON。JSON 主体是化学组留出，sensitivity_runs 保留换化学分组、按来源留出和共同波段 714 点三套对照。Atlas 01/02/09 的 R11、Atlas 02/03 的全五视图模型，均核过每个划分结果一致。复用原核心算法；外部适配把训练列筛选同步到波数坐标，Atlas 01 只比较小样本支持的 1、3、5 维，Atlas 04 对无重复结构的情况不算标签冲突指标。

**Atlas 01｜联合和分开**
![Atlas 01](atlas_results/atlas01/atlas01.png)
A：各模型与坐标方案的留出分数。B：相同维数，联合减分开的分数差。C：从与训练样本最接近的材料评估起，再逐步纳入更远的材料；实线是 $R^2$，虚线是平均绝对误差。[JSON](atlas_results/atlas01/atlas01.json)

**Atlas 02｜删掉再训练**
![Atlas 02](atlas_results/atlas02/atlas02.png)
A：不重训，删掉一块原来的贡献。B：删掉该块，允许其余视图重训。C：不同距离范围下五视图基准的表现。JSON 的 recovery 另列能否重建被删坐标和加回重建量的收益。[JSON](atlas_results/atlas02/atlas02.json)

**Atlas 03｜映回原始特征**
![Atlas 03](atlas_results/atlas03/atlas03.png)
A：去掉一类实测峰特征或计算链特征。B：从不含该视图的模型出发，只加回一类特征。C：基础模型的距离与误差。用 controls 和 triangle_checks 区分真实特征与是否算得出来的标记。[JSON](atlas_results/atlas03/atlas03.json)

**Atlas 04｜模型容量与适用范围**
![Atlas 04](atlas_results/atlas04/atlas04.png)
A：完整表征、压缩方向、不同读出模型。B：逐步增加训练结构组的学习曲线。C：R11 在越来越远的材料上的表现；更可靠的 Atlas 02 方案的近远误差另见 AD.error.atlas02。[JSON](atlas_results/atlas04/atlas04.json)

**Atlas 08｜联合方向拆回各块**
![Atlas 08](atlas_results/atlas08/atlas08.png)
A：各块加入其他块后，留出分数改变多少。B：同一块在联合和单独建模时的方向夹角余弦，越靠近 1 越对齐。C：增大评估覆盖率后 MAE 怎么变。[JSON](atlas_results/atlas08/atlas08.json)

**Atlas 09｜删掉整个 Chain，只加回三角形**
![Atlas 09](atlas_results/atlas09/atlas09.png)
A：整条路径重训后的分数，包含 Betti 和缺失掩码对照。B：两种处理的配对分数差与多项比较区间。C：五套划分是否同向。[JSON](atlas_results/atlas09/atlas09.json)

**光谱预测和回谱对照**
![光谱对照](atlas_results/spectral_baseline/spectral_baseline.png)
A：58 种材料的光谱 Tg 预测。B：留出材料实测、预测 Tg，虚线表示相等。C：按距离扩大评估范围后的 MAE。[JSON](atlas_results/spectral_baseline/spectral_baseline.json)

![测量谱回映射](atlas_results/spectral_backmapping/spectral_backmapping.png)
A：按化学组留出。B：按来源留出。两图用训练集平均谱作基准，$Q^2$ 约为 0 表示几乎没有胜过平均谱。[JSON](atlas_results/spectral_backmapping/spectral_backmapping.json)

[单体 SMILES 敏感性](atlas_results/monomer_sensitivity/monomer_sensitivity.json) 比对同一批 37 种材料，其中 27 种用已核实的重复单元、10 种只有单体代理。单体描述按每种材料做简单平均，无法表达真实顺序或比例，不混入五视图主分析。

![单体代理对照](atlas_results/monomer_sensitivity/monomer_sensitivity.png)
点为 37 种材料的留出分数，横跨不同信息组合；横线为按研究来源重采样的区间。

## 结论

**迁移的是提问和验证方式，不是 Bath 里赢过的配方。** 预测性质与还原光谱要分开判断；解释方向时，要看删掉重训后有无增量，还要看距离远和 Tg 极端的样品。只留一条方向的联合优势有部分重复，但允许多条方向后排序反转；R11 和链三角形的优势没有复现。下一步优先增加独立来源、可核实重复单元的材料，在新样本上复查这几个结论。
