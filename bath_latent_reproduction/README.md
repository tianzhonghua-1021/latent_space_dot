# Bath CO₂ 潜空间复现

从 4_latent、5_latent 和 Bath-only Atlas 选出的 15 个实验。每一步都重新做分折、拟合和绘图，不是把旧图拷一遍。

## 怎么跑

在这个目录开 PowerShell。支持 64 位 Python 3.11 或 3.12，包括之前使用的 `polybench26_spec` 的 Python 3.11.18。第一次如果缺固定版本的依赖，会在 `_atlas_core` 建独立虚拟环境并从 PyPI 安装，不修改 Conda 环境。数据与特征都在目录里；依赖准备好后可以离线复跑。

```powershell
conda activate polybench26_spec
python .\run_all.py
```

也可以只跑其中几步，或直接运行任一入口：

```powershell
python .\run_all.py --list
python .\run_all.py --only 4_latent_19h 5_latent_4f4 atlas09
python .\atlas01.py
```

脚本和它的结果同名：例如 `4_latent_18c.py` 写到 `4_latent_18c/4_latent_18c.json` 和 `4_latent_18c/4_latent_18c.png`。每个结果目录只保留这 2 个文件。4f3 原脚本还会生成 3D HTML，这里只保留 PNG 和包含相关坐标的 JSON。可单独运行的下游步骤在找不到新结果时，会读取 `Bath/pinned/` 中固定的原始对照；整批时优先使用已有的本次上游结果。任何一步失败都会写明步骤，批处理最终返回非零退出码。

## 每个脚本做什么

| 脚本 | 用大白话说 |
|:--|:--|
| [4_latent_18c.py](4_latent_18c.py) | 用 RDKit、预训练 Polymer、Chain 等空间反推 FTIR，画出每个波数处能复原多少。 |
| [4_latent_19f.py](4_latent_19f.py) | 给全谱、重点波段、不同 Chain 核调权重，看看哪个组合能提高折外 CO₂ 预测。 |
| [4_latent_19g.py](4_latent_19g.py) | 拆开 Model A/B 的各块，找出预测信息来自哪类相似关系、哪类 Chain 描述符。 |
| [4_latent_19h.py](4_latent_19h.py) | 换分折、打乱标签、看学习曲线和极端样本，检查历史性能和波段解释有多稳。 |
| [4_latent_19i.py](4_latent_19i.py) | 区分 Chain 能复原的光谱成分和复原不了的部分，再看哪一部分实际上帮助了预测。 |
| [5_latent_3c.py](5_latent_3c.py) | 把与性质有关的方向和仅解释方差的方向分开，比较去掉这些方向前后的效果。 |
| [5_latent_4f1.py](5_latent_4f1.py) | 按 FTIR 波段找局部性质方向，测其他表征能不能还原这些方向，以及复原后能不能预测。 |
| [5_latent_4f3.py](5_latent_4f3.py) | 建一个以 CO₂ 方向为第一轴的坐标系，和普通 PCA 及高维表示并排比较。 |
| [5_latent_4f4.py](5_latent_4f4.py) | 在距离相近时，比较聚合物对连线与性质方向的夹角，检验夹角更小是否对应更大的实测性质差。 |
| [atlas01.py](atlas01.py) | 比较先融合再找性质方向，和先在各模态找方向再融合。 |
| [atlas02.py](atlas02.py) | 删除一个输入并让剩余输入重训，检查掉分能不能补回来。 |
| [atlas03.py](atlas03.py) | 将联合方向拆回 Fine FTIR 波段和链构象特征，再用删除/加回测试。 |
| [atlas04.py](atlas04.py) | 比较维度、模型容量、化学覆盖与适用域，诊断 R² 卡在哪里。 |
| [atlas08.py](atlas08.py) | 在固定正则化的加性 Ridge 中量化跨模态可恢复的那一部分，以及剩余增量何时有效。 |
| [atlas09.py](atlas09.py) | 在 R11 的所有分支一起删除 Chain，单独加回 N3/N5 的接触三角形，并与同宽 Betti 对照。 |

根目录是 15 个运行入口。`_support/` 保存原始 4_latent、5_latent 实验实现；`_atlas_core/` 是 Bath-only Atlas 的实现及共用工具。实验入口和结果同名，没有 `legacy/` 或统一 `outputs/`。

## 数据与复现边界

- `Bath/2_spec_stage1_reproduction/`：原始 860 个 FTIR CSV、材料/性质表 `Dataset.csv`、两个版本的映射表 `graphs.csv`。实际材料映射读取 `data/bath1709/graphs.csv`。数据来源：[Mehryar Jafari，Bath Research Data Archive，BATH-01709](https://doi.org/10.15125/BATH-01709)（性质表、映射表 CC BY 4.0）；[Gorkem Anil Al，FTIR 历史归档](https://researchdata.bath.ac.uk/1571/)。
- `Bath/` 同时保存固定的上游特征：4_latent 重新读原始 FTIR、提取 RDKit，并使用历史 17e 的 N1/N3/N5 描述符和历史编码器一次生成的 128D 表征；5_latent 和 Atlas 读取已验证的特征快照并重新训练。不会从头预训练编码器或重新生成链构象。
- 两套分折不可混用。4_latent 的历史对照有 129 个 Item、854 条谱，主要按历史 Item 方案复跑；Atlas 使用最近的 **Bath-only、无 Yang prior** 版本，使用匹配五模态的 124 个 Item，包含更严格的化学簇分折。不要把前者的 R² 当作后者的严格泛化成绩。
- 4_latent、5_latent 原实现与上游对照来自[只读源仓库固定版本](https://github.com/tianzhonghua-1021/latent_space_tmp/tree/6e1e68dfd94b000791458235d42dea3dac38ccf0)。移植只改变运行入口、文件路径与已核验的历史 Windows 换行哈希处理；结果文件中的审计信息说明使用了哪份输入。

本次测试环境、历史对照和数值差异见 [QA.md](QA.md)。
