# 冻结 polyBERT 对照：结构相似性变了，CO₂ 没有稳定涨分

**结论：保留原 R3，仍未达到可信的 R² > 0.70。** 固定历史 FTIR 加权（1120–1200 cm⁻¹ 为 8×、3200–3400 cm⁻¹ 为 4×）。加入 polyBERT 后，普通分组和严格化学簇留出的平均 R² 从 **0.6394 / 0.5962** 到 **0.6406 / 0.5969**，差约 **+0.0012 / +0.0008**，配对 90% 区间均跨零。

## 模型怎么构建

- 以重复单元 PSMILES 为输入，使用[作者的 canonicalize_psmiles](https://github.com/Ramprasad-Group/canonicalize_psmiles/tree/729dfd20b0e909df7cb245ffbfa5ab2187ffbf8b)，然后用冻结的 [polyBERT](https://doi.org/10.1038/s41467-023-39868-6) 编码。12 层 DeBERTa-v2 的最后一层按 attention mask 对有效 token 求均值，得到 600 维向量。**不调用性质预测头，不用 Bath 的渗透率调编码器。**
- 论文给的原权重入口未能取得；本轮使用[署名的社区镜像固定快照](https://huggingface.co/xushijie/polyBERT/tree/e7dce434fb3eff37905dc114008660e5479ca9a8)的 safetensors，本地离线加载，未执行远程代码，不能证明权重与作者原件逐字节一致。模型、tokenizer 和配置哈希在 [results.json](results.json)。124 个 Item 全部得到向量，116 个唯一输入；最长 54 token，无截断、无未知 token、无回退规范化。未发现不同分组变成完全相同的模型输入。这不等于排除预训练时可能见过同一结构字符串。
- 现有 128 维编码同样覆盖 124 个 Item。加权全谱、Chain、Yang 残差和精细 FTIR 底座保持不变。先在各自的匹配分支里，用同一数值预处理、线性核/RBF 核、同一组回归和残差权重候选比较 128/600 维；然后把各自的两个候选分支加入同一个 R3 委员会，比较是否仍增加信息。R3 自带的原有分支在两边都保留，不是从 R3 彻底移除旧表征。

## 改的是表征，没改测试

124 个 Item、116 个重复单元组、88 个 Morgan 化学簇与此前完全相同。五次固定的外层五折，训练部分嵌套三折。核标准化、核类型、正则化、残差比例和组合权重都来自训练折。各次先对全队列折外预测算 pooled R²，再取均值；按组配对 bootstrap 报区间。锁定 R3 预测逐行重放一致；保留 PVA，没选表现最好的种子。这是同一已探索队列的比较，不是新膜独立验证。

| 方案 | 规范重复单元分组 | 严格化学簇 |
|---|---:|---:|
| R3 固定基线 | 0.6394 | 0.5962 |
| FTIR+Chain+128D 匹配分支 | 0.5763 | 0.5150 |
| FTIR+Chain+600D 匹配分支 | 0.5789 | 0.5394 |
| R3 + 128D 候选分支 | 0.6410 | 0.5955 |
| R3 + 600D 候选分支 | 0.6406 | 0.5969 |

- **作为匹配分支**，polyBERT 在化学簇上的点估计多 0.0244，但是 90% 配对区间 **[−0.0387,+0.0734]**，不是稳定优势。
- **加进完整 R3 后**，相对加入 128D 的版本，差值为 **−0.0004 / +0.0014**，两种区间跨零。即使新分支拿到 **9.6% / 10.4%** 平均权重，也没有带来稳定精度增益。委员会权重不是对化学机理的证据。
- **从 latent space 看**，在折内比较两个编码器的非对角相似度排序，Spearman 约 **0.48–0.49**，确实不只是换维度；但不能由几何变化推出更好的 CO₂ 外推。重复单元编码也不会直接记录同一结构的制膜、干燥、热处理和测量条件。

## 哪几张图

- [图 a](evaluation.png)：整套模型没有达到 0.70，匹配分支的点估计不能代表完整 R3。
- **图 b**：配对区间，最直接支持“换 polyBERT 没有可靠增益”。
- **图 c**：新结构分支分到更多权重，但权重不等于泛化提升。
- **图 d**：两套 latent space 的化学近邻排序不同，不能把它们当作同一表示。
- [上一轮波段图 b、c](../round9_ftir/evaluation.png) 支持保留 8×/4×；[第 7 轮报告](../round7/README.md)给出误差预算和优先复核样品。更换 600 维编码器以后，余下差距仍不是靠一个 PVA 值能填平。

## 复现

Bath 用固定只读源检出。将上述固定镜像的 model.safetensors 和 results.json 所列的 tokenizer/配置文件取到模型目录，保持 1_Pooling 子目录；在独立环境中安装 CPU PyTorch 2.7.1、Transformers 4.49.0、SentencePiece 0.2.1 与仓库依赖。将作者的 canonicalizer 检出到上述固定提交；将杨数据预处理输出放在两个仓库之外。

```sh
python round9_polybert/polybert_benchmark.py --source "$SRC" --external "$TEMP/yang_structures_morgan_lt_0.70.csv" --model "$MODEL" --canonicalizer "$CANON" --out round9_polybert/results.json
python round9_polybert/figures.py
```

不上传原始测量、嵌入、模型权重或 tokenizer。本目录 PNG 为 600 DPI，配套逐 panel 数据。
