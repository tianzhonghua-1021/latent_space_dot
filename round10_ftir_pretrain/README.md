# 外部聚合物 FTIR 预训练：补谱更准，CO₂ 预测没有涨分

**没有达到可信的 R² > 0.70。** 保留原模型和分组，只增加外部光谱编码。线性与非线性预训练都没有让完整模型可靠提分。

## 用了哪些数据

[Open Specy 数据与论文](https://doi.org/10.1021/acs.analchem.5c00962)的固定快照有 **46,110 条 FTIR 记录**，32,453 条标为塑料，不等于 32,453 种聚合物。剔除 Gicquel 合成谱、反射谱、缺段或强度方向不可靠的谱。作者公布的标准化流程将数据统一为吸光度；对元数据未写强度单位的谱另做正峰方向筛查。

- **主实验**：834.3–3358.1 cm⁻¹（448 点），**10,157 条、18 个来源、40 个库内材料类别**。在 Bath 的 124 条 Item 均谱与 811 条单谱中检查近似拷贝；主库无条目同时超过形状余弦 0.995 和导数余弦 0.98。此步骤只用 X，不用渗透率。
- **增量实验**：1263.4–3358.1 cm⁻¹（372 点），20,239 条中剔除 33 条与任一 Bath 单谱高度相似的记录，最终 **20,206 条**。谱更多但波段和来源都变了，不是样本数的单因素对照。外部编码未覆盖 1120–1200 cm⁻¹，原 R3 全谱分支仍保留完整两段。
- 主库中 PE、聚酯、PP、PS 合计约 86%；按材料大类样本数的 −0.75 次方降权，并做不降权对照。多条谱可来自同一材料或老化系列，例如 [MicroPlastiX](https://www.radar-service.eu/radar/en/dataset/HPSpxPwxRFlPVNFr)；不能从名字证明与 Bath 的重复单元完全不重叠。[FTIR-Plastics](https://zenodo.org/records/11176740)还有 6,000 条实测谱，但只含六种常见塑料，本轮未将它当作化学多样性的扩充。

## 如何构建和测试

把外部谱插值到 Bath 的相同波数点，逐谱平滑、部分去慢变基线、中心化及 RMS 标准化。随机遮住六段光谱，每段 32 点。线性模型用低秩岭回归将光谱压到 32 维；神经版用 128–32–128 隐藏层，在损失函数中强调被遮住的点，训练 30 个 epoch。编码器不用 CO₂ 标签，训练好就冻结。对照包含同维度、只在训练折上拟合的 Bath PCA、外部 PCA、同架构未训练网络。

把 32 维向量转成线性核或 RBF 核，加到固定 8×/4× 加权 FTIR + Chain + 残差候选，保留原 R3 全部候选。用同一参数网格、内层三折和融合规则。在完整 124 个 Item 上按 116 个重复单元组及 88 个严格化学簇分别做五次外层五折。每次按全队列折外预测计算 pooled R²，再对五次取均值；90% 配对区间按组 bootstrap，反映固定预测的差值，不是新样品的置信区间。未删 PVA，未挑种子，原 R3 逐条重放一致。

| 完整模型 | 普通分组 R² | 严格化学簇 R² |
|---|---:|---:|
| 原 R3（8×/4×） | 0.6394 | 0.5962 |
| + 10,157 条线性预训练 | 0.6388 | 0.5952 |
| + 20,206 条线性预训练 | 0.6394 | 0.5944 |
| + 10,157 条非线性预训练 | 0.6394 | 0.5959 |

## 从 latent 和化学角度怎么读

在 3,969 条、8 个外部材料类别留出的主库测试上，遮挡重建 RMSE 从外部 PCA 的 **0.835** 降到线性 **0.735**、非线性 **0.667**。改善不是每段都一样：羰基窗口 1740–1800 cm⁻¹ 和 3200–3358 cm⁻¹ 降得比较清楚；1120–1200 cm⁻¹ 三者都难补，两个掩码模型都没有比外部 PCA 好。非线性向量和 Bath-only PCA 的核近邻排序相关约 **0.46–0.47**，确实学到了不同的几何；但相对 R3，R² 差值的 90% 区间普通分组约 **[−0.00092, +0.00109]**，严格化学簇约 **[−0.00134, +0.00104]**。跟同架构随机网络比较也不稳定。

外部重建训练奖励波段共现，不直接奖励对 CO₂ 的扩散/溶解有用的方向。羰基或含 OH 组分的固有峰可以被推回，却不能仅据此确定膜自由体积、制膜、含水量和渗透测试条件。低/高外部谱相似度的两个三分位都没有显示稳定的 MAE 改善。非线性匹配分支的内外层平均 RMSE 分别约 0.806/0.742 与 0.796/0.766，看不到内层极低而外层暴涨；这不是预训练记忆或目标任务完全不过拟合的证明。负结果限于本次库及补谱目标，不排除跨仪器同材料不变性、或用膜传输性质参与的预训练。

## 哪几张图支持结论

- [图 a](evaluation.png)：完整分组结果，所有所画模型均没达到 0.70。
- **图 b**：相对原 R3 的 90% 配对区间，直接检查是否提分。
- **图 c**：外部材料类别留出下预测被遮波段的误差；说明预训练会补谱，不能当成 CO₂ 证据。
- **图 d**：按最接近外部谱的相似度取最低/最高三分之一；更接近外部库也没有明显误差改善。谱相似度不是预测置信度。

## 复现

本目录不上传原谱、单样本嵌入或训练权重。固定光谱快照 URL 和 SHA-256 见 prepare.py。除此 repo 的依赖，需 rdata 1.1.0、xarray 和 tqdm。数据含按来源署名及 CC BY-NC 条目，本轮只作本地科研评估。SRC 为固定只读源仓库；Yang 数据按 [Round 3](../round3/METHODS_AND_FIGURES.zh.md) 准备。以下均在目标仓库执行：

    python round10_ftir_pretrain/prepare.py --source "$SRC" --rds "$TMP/raw.rds" --window 830 3360 --out "$TMP/broad.npz"
    python round10_ftir_pretrain/prepare.py --source "$SRC" --rds "$TMP/raw.rds" --window 1260 3360 --out "$TMP/large.npz"
    python round10_ftir_pretrain/scan_overlap.py --source "$SRC" --corpus "$TMP/broad.npz" "$TMP/large.npz" --out round10_ftir_pretrain/scan_overlap.json
    python round10_ftir_pretrain/transfer.py --source "$SRC" --external "$TMP/yang_structures_morgan_lt_0.70.csv" --corpus "$TMP/broad.npz" --out round10_ftir_pretrain/broad.json
    python round10_ftir_pretrain/transfer.py --source "$SRC" --external "$TMP/yang_structures_morgan_lt_0.70.csv" --corpus "$TMP/large_screened.npz" --out round10_ftir_pretrain/large.json
    python round10_ftir_pretrain/nonlinear.py --source "$SRC" --external "$TMP/yang_structures_morgan_lt_0.70.csv" --corpus "$TMP/broad.npz" --out round10_ftir_pretrain/nonlinear.json
    python round10_ftir_pretrain/figures.py

PNG 为 600 DPI；按环境回退字体已写入 [panel_data.json](panel_data.json)，每个 panel 数值都可独立重绘。
