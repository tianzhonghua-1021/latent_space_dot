# Bath 单模态、光谱回译与角度对照

这一组脚本先回答三件事：单个输入里能否找出一条 CO₂ 方向？光谱中哪些信息可以从结构侧猜回来？在离得差不多的材料中，顺着性质方向走是否对应更大的实测差异？随后才交给 Atlas 判断这些方向放进联合模型后是否仍有用。

## 文件做什么

- **run.py**：运行下面三个实验，再画一张四格图。它把原项目的核心对照改成同一 Bath 队列、同一化学簇留出规则。此脚本是可复跑的同口径重做，不是复制历史 JSON，也不声称逐项重放历史脚本的参数、样本和分数。
  1. **单模态找轴。** 每次只看一种输入：全谱、Fine FTIR、RDKit、Polymer 或 Chain。比较用 CO₂ 找到的一条 Ridge 方向、不看 CO₂ 的第一主成分、全维线性和全维 RBF。方向和预处理只用训练折，读出正则用三折内层选，外折只打分。这来自 [5_latent_3e](https://github.com/tianzhonghua-1021/latent_space_tmp/blob/41a4f0f0be81e208abc978e8ede9af6dfb2fbdb6/5_latent_3e_property_aligned_latent_manifold.py) 和 [5_latent_3f](https://github.com/tianzhonghua-1021/latent_space_tmp/blob/41a4f0f0be81e208abc978e8ede9af6dfb2fbdb6/5_latent_3f_property_direction_differential_validation.py) 的性质方向思路。
  2. **从结构猜回实测谱。** 只给模型 RDKit、Polymer、Chain 中的一种或几种，用训练折光谱拟合 PCA24，让 Ridge 预测这些谱坐标，再还原成原波数网格上的吸光值。全程不使用 CO₂。把留出谱的误差与“每个人都猜训练折平均谱”比较：Q² 大于零更准，小于零更差。单独汇报三个历史窗口。思路来自 [4_latent_6c](https://github.com/tianzhonghua-1021/latent_space_tmp/blob/41a4f0f0be81e208abc978e8ede9af6dfb2fbdb6/4_latent_6c_cross_modal_spectral_grounding.py) 和 [4_latent_18c](https://github.com/tianzhonghua-1021/latent_space_tmp/blob/41a4f0f0be81e208abc978e8ede9af6dfb2fbdb6/4_latent_18c_ftir_wavenumber_recovery_visualization.py)。结构能猜到一个波段，不等于它能把这个波段的性质信息替掉。
  3. **同距离比角度。** 对一条留出材料，在同一测试折内挑两个不同化学簇的邻居。它们离锚点的距离相差不能超过 10%，但对训练折 CO₂ 方向的绝对余弦至少相差 0.20；在满足条件的组合里取角度差最大的一对。配对完全不看测试标签，配完才看实测性质。样本可重复成为不同锚点的邻居，所以只报告描述比例，不把每次比较视为独立、不报显著性。
- **test_run.py**：三个小测试，不跑 Bath；检查已知的 Ridge 方向是否找对、角度配对是否排除了同化学簇，以及一批核预测是否等同于逐个正则的直接岭回归计算。

## 怎么跑

如果用总入口，无需手动执行本文件。也可在解压根目录、安装项目依赖后运行：

```powershell
python .\legacy\test_run.py
python .\legacy\run.py --core .\_atlas_core --source .\_atlas_core\_inputs\bath --out .\outputs\legacy
```

这组实验只用 Bath 的固定特征快照，不下载其它数据或模型。两个主分折方案各五个种子、五个外折；每次训练和测试不共享 Morgan Tanimoto ≥.70 连通化学簇。所有结果都是 124 条材料记录、88 个化学簇的留出结果。这不是独立外部试验。

## 对照结果怎么读

- **图 a**：Fine FTIR 的 Ridge 单轴 A/B 为 R² **.379/.352**，PC1 **−.037/−.038**；Chain 的单轴 **−.121/−.064**，全维 RBF **.206/.266**。一个有监督轴可以留住不少 Fine 信息，但不能把每个模态都压成一根轴。
- **图 b**：RDKit + Polymer 的全谱 Q² **.271/.284**，Chain 单独 **.135/.121**。这些是部分回译，不是复原了完整光谱。
- **图 c**：结构能回译的程度随波数变。比如 RDKit 在 3200–3400 cm⁻¹ 的 pooled Q² 是 **.347/.385**，Polymer 在这个窗口是 **−.012/−.023**；这不能直接读成 CO₂ 预测强弱。
- **图 d**：Fine FTIR 中，在成功匹配的留出比较里，更贴近性质方向的一边有较大实测差异的比例是 **88.6%/87.9%**，差值中位数 **1.17/1.02 log₁₀ Barrer**。这里是 220/215 次锚点比较，含重复材料；不能推出因果或普遍规律。

聚合 JSON 记录每个波数的 Q²、分折分数、逐种子摘要及描述性角度对照，不含单样本预测或光谱。PNG 为 600 DPI。
