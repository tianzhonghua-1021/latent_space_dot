# Bath-only 复跑参考结果

同一个 Bath 数据集上，固定 124 条记录、88 个化学簇，CO₂ 渗透率对数为目标。所有监督拟合去掉 Yang 先验；冻结 Polymer 与 Chain 特征快照不变。A 和 B 是同一队列的不同分折，不是两个独立实验。

| 实验 | 两套严格分折 A / B |
|---|---|
| 旧阶段精选｜仅 Fine FTIR 的 Ridge 性质单轴 | R² 0.379 / 0.352 |
| 旧阶段精选｜RDKit + Polymer 回译完整 FTIR | Q² 0.271 / 0.284 |
| Atlas 01｜联合 5 轴 / 分开 5 轴 | R² 0.442 / 0.436；对照 0.285 / 0.319。差值只有 A 的点态 95% 区间排除 0。 |
| Atlas 02｜五合一 / 去 Fine 重训 / 去 Chain 重训 | 0.494 / 0.487；0.421 / 0.438；0.433 / 0.426。两者点态区间均为负，但同时区间跨零。 |
| Atlas 03｜移除 Fine 1500–1800 cm⁻¹ 特征组再重训 | ΔR² −0.018 / −0.016；两套同时区间均跨零。 |
| Atlas 04｜相同线性读出，5 轴 / 40 轴 / 全维 | 0.477 / 0.470；0.489 / 0.482；0.508 / 0.482。加维度未解决外推。 |
| Atlas 08｜五视图全维加法 Ridge | R² 0.508 / 0.482。模态的联合得分扣除余下模态同正则回填，逐点等于加入模态前后的预测差。数值误差 < 4×10⁻¹⁴。全谱是 Fine 和 Chain 转向的主要来源。 |
| Atlas 09｜完整 R11 / 无 Chain / 只加回三角形 / 等列数 Betti | 0.521 / 0.544；0.444 / 0.450；0.540 / 0.571；0.398 / 0.425。 |

**怎么写结论：**Atlas 09 相对无 Chain 的三角形加回点估计 **+0.096 / +0.121**，点态区间为正，两套同时区间跨零，不能沿用原含先验分析的强结论。相对同列数 Betti 的 **+0.141 / +0.146**，同时区间两套仍为正。Fine 的 1500–1800 cm⁻¹ 在无先验版本中是候选，不是定位已确认的单峰机制。完整测试未达到 0.70。现阶段论文最硬的是联合 Ridge 的分解与可复核的图统计对照，不是权重旋转或化学因果推断。

- [原数据重放](results/raw/raw_replay.json) · [精选 4/5_latent 图](results/legacy/legacy.png) · [精选 4/5_latent 数据](results/legacy/legacy.json)
- [01 图](results/atlas01/atlas01.png) · [01 JSON](results/atlas01/atlas01.json)
- [02 图](results/atlas02/atlas02.png) · [02 JSON](results/atlas02/atlas02.json)
- [03 图](results/atlas03/atlas03.png) · [03 JSON](results/atlas03/atlas03.json)
- [04 图](results/atlas04/atlas04.png) · [04 JSON](results/atlas04/atlas04.json)
- [08 图](results/atlas08/atlas08.png) · [08 JSON](results/atlas08/atlas08.json)
- [09 图](results/atlas09/atlas09.png) · [09 JSON](results/atlas09/atlas09.json)

本机跑完，可先读 [总说明](README.zh.md) 中的 `compare_results.py`，再将对应 JSON 与上述汇总比较。GitHub 的 `results/` 不含原始谱、逐样本预测或输入特征矩阵。独立运行请用私发 ZIP，不直接 clone 这个子目录来跑。
