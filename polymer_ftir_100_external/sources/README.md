# 来源与再利用

- `pasz_2025`：Paszkiewicz, Walkowiak, Irska, Smigielski, Piesowicz, Hejna, Dudziec & Barczewski. [Zenodo 18923448](https://doi.org/10.5281/zenodo.18923448)，CC BY 4.0。PEF.dpt 与 PBF_F.dpt 按原文件复制。性质来自[论文表 3](https://www.mdpi.com/1996-1944/18/17/4040#tab3)，重复单元据论文图 5 转录。
- `diepenbroek_2025`：Diepenbroek, de Beer & Kooij. [4TU 数据](https://doi.org/10.4121/c4b36806-f5de-49c3-85c1-3601b4163e4d.v1)，CC BY 4.0；[论文](https://doi.org/10.1016/j.polymer.2024.127934)。只取同一样品编号 EDi-8b 在 FTIR、DSC 和溶胀表里的交集。原始 DPT 从公开 ZIP 提取，文件内容未改。共聚网络不存在唯一的一根可用于短链模拟的重复单元，不将其写成某种确定的二元排列。
- `benes_2026`：Beneš, Sedláček, Kopilec & Hodan. [Zenodo 21096098](https://doi.org/10.5281/zenodo.21096098)，CC BY 4.0；[论文](https://doi.org/10.1021/acspolymersau.6c00063) 表 1、2。四个不同单体组合组成的交联网络，每个组合只留一个配方，不把变比例的 P3/X3 或回收样计入。原始 SPA 来自归档；读取其中已有的波数—强度对，不对已有谱做 FFT。
- `bella_2021`：[Zenodo 14748633](https://doi.org/10.5281/zenodo.14748633)，CC BY 4.0；[论文](https://doi.org/10.1021/acssuschemeng.1c01882) 图 2、3a、4、5a。四个公开 XLSX 原样复制，仅选用两条 A:B 谱列，不重新拟合 Tg。DSC 数值曲线见图 3a/5a 的工作簿，Tg 来自论文图标注。PL 是天然异质木质素，LM2 是不同共价架构的三维网络，两者都不填造单一重复单元。
- `hubina_2024`：Hubina、Darabut、Lobko、Hnát、Merna 与 Bouzek，[Zenodo 13384465](https://doi.org/10.5281/zenodo.13384465)，CC BY 4.0；[论文](https://doi.org/10.1039/D4RA06443G)。原样保留 3 条仪器数值谱与 Table 3。DAP-0.3Q 的 Tg 在原表为 n/a，只记录其实测 Td10，不以 TGA 代替 Tg。
- `glosz_2022`：Głosz 等，[Mendeley Data v1](https://doi.org/10.17632/2yrw73rwpn.1)，CC BY 4.0；[论文](https://doi.org/10.1016/j.eurpolymj.2021.110878)。复制原始谱 TXT 与同名 DSC TXT、带温度标注的仪器 TIFF。谱中逗号是小数点，文件末尾的 `--` 不是测量数值；不外推 3500 cm⁻¹ 以上。
- `pellis_2020`：Pellis、Weinberger、Gigli、Guebitz 与 Farmer，[York Research Database](https://doi.org/10.15124/73d14ed1-52b1-4a0f-bf32-0b4766e81bf8)，归档页面标注 CC BY；[论文](https://doi.org/10.1016/j.eurpolymj.2020.109680)。保留 13 条 PerkinElmer ATR 数值谱，在 `spectra.zip` 中逐条存放，`records.json` 记录原目录及每条 SHA-256。原下载 ZIP SHA-256 为 `0f2d73067ce9fbb33a2cc345bc4e4b088a2cd31ffc76fba3f66c906e0c894b1a`。按原始 FTIR/TGA 文件的同批次编号核对；Td50 保留原热重数据压过 50 wt% 的两条数值、源文件哈希和行号，可复算。三条 TGA 多次越过阈值，未填 Td50，只使用论文报告的同材料 DSC Tg。保留有明确主链的低分子量聚酯，不纳入作者报告 DP 约 3 的 3,4-BHMF 三条；两条 R31B/R32A 谱的档案目录与 DSC/TGA/NMR 样品归类相冲突，暂缓入库。采用 BE3A 的二乙基己二酸酯路线补足同一己二酸重复单元，不把不同酯原料计为不同聚合物。重复单元按论文 Scheme 1 建立；单体缩写以论文为准，不采用归档说明对 1,4-BHEB 的重复误写。
- `kulyabin_2026`：Kulyabin 等，[St Andrews 研究归档](https://doi.org/10.17630/32a82d0d-e1f0-4f02-9758-799e8b1ec826)，CC BY；[论文](https://doi.org/10.1002/anie.202521838) Scheme 3 和 Table 5。原始 IR.zip SHA-256 `13eed75b45e27cc71691160ff55b368f07d84ffc2432aec88cdb2e3773d6e250`。只保留 `IR/PK411-1.txt` 的原样文件，`IR PET.xlsx` 的图表 3 标为 PHMB，指向 PK411-1 的完整数字序列。其结构并非 PET。PET-p 谱虽在档案里，但与论文物性用的 PET 批次未确认，未计入。
- `saini_2025`：[St Andrews 开放档案](https://doi.org/10.17630/15c7c187-a8d6-42db-abea-c5df539e14e6)，CC BY；[论文](https://doi.org/10.1021/acssuschemeng.5c00886)。保留仪器原始 `EG Paper data/IR DATA/g80.txt`；同一档案的 `DSC/g80.pdf` 给出样品 g80、扫描第三程序段和 Tg Mid -51.2 °C。另两份相同仪器扫描的分析导出也报告同一中点。原 ZIP SHA-256 `7e58f5f157ada37dcaa756a48715b5fc2c1b4158c6473e26679f97c2d50daa0c`。其他二醇产物暂无能逐条核对的数值红外，不计。
- `lozano_2026`：[St Andrews 开放档案](https://doi.org/10.17630/1055803e-69dd-42f1-a3e0-d0fdd75983a1)，CC BY；[论文](https://doi.org/10.1002/anie.202525705) Figure 2E/F 和相邻说明。按原料、Table 1 entry 2、Table 2 entry 3 对应各自的仪器 TXT；分解温度是文中报告的 TGA onset，不是 5%、10% 或 50% 失重的温度。原 ZIP SHA-256 `ac297fdd3e3431cc7f998808e8b1d7017eab369ab96c84b49342269df8cf365b`。同一化学体系的反应条件和手套/O 型圈样品不重复计数。
- `schweng_2025`：Schweng、Naryskina、Blocher 与 Woodward，[Zenodo 16572485](https://doi.org/10.5281/zenodo.16572485)，CC BY 4.0；[论文](https://doi.org/10.1039/D5GC03906A) Figure 2d、Table 1。原始 `FTIR.7z` SHA-256 `e9d7fc7442f4ef05ae05e232223ed9df351a669d64c7f369ce0256b25bc36e3d`。选不同骨架的 B-HCP-3、D-HCP-3，两条 TXT 保持原字节，数值强度单位按源文件不作推定；比表面积为氮气吸脱附所得 BET 样品组均值。不同催化剂用量和油来源变体不另计。
- `perret_2021_pet`：Perret 等，[Mendeley Data v2](https://doi.org/10.17632/gx9mbxvnf2.2)，CC BY 4.0；[论文](https://doi.org/10.1016/j.dib.2021.107416)，Table 3。以 `brukeropus==1.4.3` 读取原始 `ATR-FTIR/DR1_1.0` 的主吸光度块 `a`，用 17 位有效数字导出波数、吸光度（无平滑、峰位校正或采样改动）。不发布仪器文件里的非数据元信息；记录仪器文件和数值导出的 SHA-256。DR1 的 DSC 原曲线为 `DSC/ExpDat_DR1-1.txt`。仅保留同化学结构的一条 PET；DR2/DR4 的牵伸比变化不计新聚合物。
- `morozov_2019`：Morozov 等，[Mendeley Data v1](https://doi.org/10.17632/wcx58k2rp2.1)，CC BY 4.0；[论文](https://doi.org/10.1016/j.dib.2019.104626)，Figure 2b、Table 1。原始文件 `FTIR spectra/Figure 2b SHPPhNB.0` 同样用 `brukeropus==1.4.3` 的 `a` 块导出数值（不调谱）；电导率只选 100% 的磺化氢化聚合物膜，不使用其与 PVDF、离子液体等共混的数值。不将只换反离子的膜计作不同骨架。
- `bhuyan_2023`：Bhuyan 等，[Mendeley Data v1](https://doi.org/10.17632/6f2cgkv86x.1)，CC BY 4.0；[论文](https://doi.org/10.3390/gels9050426)，§2.1、§2.2.1 和 Figures 1–3。原 ZIP SHA-256 `641bf366b2469e5fb055abb7822b6a51dab4d69a0d9a0afb1ac460742d4dc301`。从 `1. FTIR/FTIR .xlsx` 导出无修改的 Sheet1 数值；Sheet2 完全重复、不计数。原谱特征带 1035、1149、1610 cm⁻¹ 对应论文 Figure 3b 凝胶，而非 Figure 3a 单体粉末。条件只按同研究配方对应，光谱工作表未标逐片试件编号；保留论文中 10 kGy 代表样的平衡吸水率，其他剂量不计新聚合物。
- `cheng_2019`：Cheng 等，[Dryad](https://doi.org/10.5061/dryad.7q704rn)／[Zenodo 官方镜像](https://doi.org/10.5281/zenodo.4997776)，CC0；[论文](https://doi.org/10.1098/rsos.190196) Scheme 2、Figure 3、Tables 3 和 5。原始 `data.rar` SHA-256 `ac80ce5625c232e87608dfe0c2dc260f369a3e30fc2fca5bd2e4834fe57380ae`。四条数字曲线从 `ATR FTIR-PIs.xlsx / Sheet1` 分别按标题提取。工作簿列头写 %T，但 1713–1722 cm⁻¹ 是向上的吸收峰，部分列有负基线；不臆改格式或吸光度单位，原强度原样写入，确认波数覆盖 559–3698 cm⁻¹。DSC Tg、DMA Tg 分列，PMDA 无可靠 DSC Tg，不用 DMA 值补填同一字段。实测性质一律用对应表中的新合成材料，不使用表中的参考聚酰亚胺或重复合成路线。
- `zeng_2026`：Zeng 和 Luo，[Mendeley Data v1](https://doi.org/10.17632/bh85967jdz.1)，CC BY 4.0。原 ZIP SHA-256 `a950384e6ea3849fca28b1693ff0694ce24bcb0bcd45d09a46e35e2dfb32205b`。以归档 `FTIR` 中的未浸泡 TPAE 和纯 PA1012 粒料，对应 `GPC/table-1785423660368.csv` 中 “TPAE Original” 和 “PA1012 Original”。只导出数值区，保留仪器文件 SHA-256 及表位置。PA1012 谱在约 400 和 3996–4000 cm⁻¹ 处有 10 个仪器边缘零值，归档保留，转换吸光度时仅跳过公共网格外的这些零值。没有把酸处理后的分子量变化另算聚合物；原归档公开物性来自 GPC，不假填 Tg 或论文 DOI。
- `anisko_2025`：Aniśko-Michalak、Sokolohorskyj、Szafraniak-Wiza、Kosmela 与 Barczewski，[Zenodo](https://doi.org/10.5281/zenodo.18946029)，CC BY 4.0；[论文](https://doi.org/10.1021/acsomega.5c00636) Table 3。原 `FTIR_spectra.zip` SHA-256 `53c81199d1ae432b91b0f2c82c0b09c02fc8802756a92c1584d25fde58bc5f9f`。取样品编码 `LDPE-SBC-818_0` 未老化谱的第 2 次扫描，数字区保留 3736 个点；原标为吸光度。OIT 取论文表 3 的未老化、190 °C 条件下的均值，不把温度不同的试验或不同的商业牌号另算。
- `staiano_2026`：Staiano、Marturano、Dal Poggetto、Di Lorenzo、Hakkarainen 与 Sun，[Zenodo](https://doi.org/10.5281/zenodo.21451752)，CC BY 4.0。保留 `PLLA` 和 `TAP04` 的数值段（600–4000 cm⁻¹，归档标注在 1748 cm⁻¹ 做过归一化），通过档案配方表和 `Non-isothermal crystallization data - Tp.txt` 配对。物性为干燥氮气下 5 K/min 降温的 DSC 结晶峰（不是 Tg 或 Tm）。TAP04 是含共价长支链的代表样；同一支化化学的其他配比不另计。
- `bai_2018`：Bai、He、Huang、Yang 与 Dai，[Mendeley Data v1](https://doi.org/10.17632/fhrypr7rdv.1)，CC BY 4.0。原 `FTIR.7z` SHA-256 `5f53ae7f72ae42a97e3d22a00d49839bad02523b1f5a6344d15bcf1d244140c2`；原 `TGA.7z` SHA-256 `6380d2242150f4f244b92d75cda78a1c619d933d8e102aa254d37a130fd4ca04`。只录分子身份和编号互证的 1-PNB、2-PNBCA、6-PNBTES；将低波数与高波数之间的原始数字转存，保持逐点一致。纵坐标数值约 0–1，且吸收带是向下的，按分数透过率解释。原始 TGA 明确为相对质量 %；保存跨越 50% 的两行源数值、索引、计算方式。PVNB、PNBMT、PNBYA 跨仪器序号不同，暂不纳入。
- `florekova_2026`：Floreková 等，[Zenodo](https://doi.org/10.5281/zenodo.18196625)，**CC BY-NC 4.0**；[论文](https://doi.org/10.1016/j.seppur.2025.135107)。只采用无填料 `neatPebax` 数值谱和 DSC 工作簿第二次升温行 4。两个熔点分别属于 PEO、PA 链段；谱及其派生特征仅适用原许可下的非商业使用。没有使用 PSF 支撑膜的气体数据，也没有当成不同聚合物计入各填料/配比。
- `lu_2026`：Lu 等，[Mendeley Data v1](https://doi.org/10.17632/bgsfv5w7sr.1)，CC BY 4.0。原 ZIP SHA-256 `4a289a66dfaee7f46cd09b82bfa0c0ba81a0c1daba0c38320ef4dd3116512319`。FTIR 和 DSC 共用编号 1 和 10，另由力学目录 `PBAT/1.1.txt` 和 `50%/10.1.txt` 核对化学归属。Tg 取仪器原图明确标注的 ISO 中点而非由图上曲线估计；Tm 取原始 DSC 数字记录第二次升温中的同一吸热峰局部极小值，位置由仪器标注的峰区确认。未强行将末尾编号 13 指定为 PBAD；作者归档尚未提供可独立核对的编号钥匙。
- `lozano_2026` 的 Tg 补证：出版方 [支持文件](https://pmc-oa-opendata.s3.amazonaws.com/PMC13110760.1/ANIE-65-e25705-s001.docx)（NIH PMC 开放归档，SHA-256 `dc62c4ca931cbde3abc1cdce8f9d7adb904d5e5b87e8c39c52f63ef5f7b50d81`）Figures S7、S21、S69 明确给出原丁腈橡胶、Table S2 entry 2 聚胺、Table S4 entry 3 聚醇的 DSC Tg；对应光谱位于 S4、S19、S66，归档文件与此前入库的完全一致。把三种材料补进 Tg 子集，但不重复增加总体材料数。其基础单体和共价后修饰明确，不假定唯一无规链序列。
- `pellis_2020` 的 Tg 补证：[出版方 Supplementary Table 2](https://ars.els-cdn.com/content/image/1-s2.0-S0014305720304900-mmc1.docx)，SHA-256 `3026f6bd87e34fcdc5f3fc1b7594ac52bfe7bf486aab3a8a17ae33aa080ac4c8`，按同一批次补记 BD2B、BM1B、BM2A 的实测 DSC Tg。有同批次补充表标注的已有数据，优先使用批次值而不是论文主文的材料层级摘要；差异在源记录的审计注释中保留。1,4-BHEB 系列在同一补表明确未报 Tg，不把熔点或冷结晶温度当 Tg。
- `kulyabin_2025_polyamides`：Kulyabin、Lozano Perez、Xu、More、Sampathkumar、Pancholi、Rennie、Hämmerling、Zysman-Colman、Kumar 与 Tan；[St Andrews](https://doi.org/10.17630/b07996e5-71c7-4c7d-a9c2-f39fc07172ca)，CC BY；[论文](https://doi.org/10.1021/acs.macromol.5c02730) Table 1 和 Figure 1。原 ZIP SHA-256 `b0dafbcaa62466e153498038f03236a1d1f1a4f2afa8ee3b2746e0495cac953a`。只取 PA‑2（癸二酸）和 PS‑2（4,4′-二硫代二丁酸），使用相同商业二聚脂肪族二胺 Priamine 1075，不将 Priamine 1074/1075 的商业原料差别当成第二套精确单体结构。PA‑3 没有可读原始数值谱也没有 Tg，未计。两条谱原文件保留，Tg 补入宽口径，不计精确单体结构。

## 2026-12-05：新增三项同时满足的四种结构

- **Gamberini 等（1）**：[AMSActa 原始档案](https://doi.org/10.6092/unibo/amsacta/8384)，CC BY 4.0。只提取固化表标明的 DOM-MVL 两列，不使用未固化的光谱。转为数字 CSV 时把十进制逗号转成点；原强度为约 0–1 的透过率分数。论文表 3 第二次 DSC 加热、淬冷后 Tg 32 ± 1 °C。
- **Konieczkowska 等（1）**：[RepOD 原始档案](https://doi.org/10.18150/3B7ZZS)，CC BY 4.0。以仓库文件 MD5 核对原始 FTIR，仅抽取数值两列，不重构光谱。与论文表 1 的同名偶氮吡啶修饰样品配对，不使用未修饰的对照 Tg。
- **Du 等（2）**：[Borealis 原始档案](https://doi.org/10.5683/SP3/YFANDE)，CC BY-NC-ND 4.0。ZIP 内是官网下载的、未修改的两份数据文件。实测 Tg 来自[论文图 7 的明确数字标签](https://pmc.ncbi.nlm.nih.gov/articles/PMC12694544/#polymers-17-03125-f007)，不是截图拟合。公开版不包含这两种的派生特征，只能按顶层 README 在本地非商业生成。

- **Du 等：β-月桂烯共聚物（2）**：[Borealis 原始档案](https://doi.org/10.5683/SP3/0ZYXDP)，CC BY-NC-ND 4.0；[论文](https://doi.org/10.1002/pi.6767) §§2–3、图 3B。未交联的嵌段共聚物和统计共聚物是独立合成、已有实验表征的两种链架构，不是同一种链换配比。实测 DSC Tg 分别为软段 −62 °C（硬段 +52 °C 单列）和 −11 °C；不使用 Fox 估算。ZIP 内原始谱文件未经修改，公开派生特征保留为空。

- **Cowger 等，共 7 种（含 PET 代表样替换）**：[实测归档](https://doi.org/10.5281/zenodo.7772572)，CC BY-NC 4.0；[论文](https://doi.org/10.1007/s00216-024-05127-w) Sample preparation 段；[原试剂盒 DSC 技术说明](https://www.hpu.edu/cncs/cmdr/img/polymerkit1.0_marketingbrochure.pdf)。从作者发布的 ATR plate 2 明确命名的数值行提取原波数（399.2773–3996.632 cm⁻¹）和吸光度，不改变数值。通过 cell_information.csv 的同一 Plate/Cell 追到 HPU 编号，再从 library_metadata.csv 的同一编号读取 Tg/Tm。原归档未给出 DSC 的升温程序，不填猜测值。ABS 与 EVA 不编造唯一重复单元；商业添加物未作独立排查。PET 改以同一 HPU 编号下同时有实测 FTIR、DSC Tg 和 Tm 的样本作代表；Perret 的 DR1 谱和 Tm 原记录仍保留在 perret_2021_pet 目录作为同化学结构的独立数据，不与 PET1_HPU 混用，也不重复计数。

- **Paszkiewicz 等新增 epNR 原料**：[CC BY 4.0 仪器数据](https://doi.org/10.5281/zenodo.18923448)原封保存 eK.dpt。对照论文图 5(c) 和 §2.2/§3.3，谱中的 837、876、1377、1448、2856、2920、2962 cm⁻¹ 特征和环氧化天然橡胶一致；第二次升温的 DSC 文件指向同一原料，论文报告约 −23 °C。只计一个独立原料，不计未能确定共价身份的混配材料。原始全谱保留约 2361 cm⁻¹ 处对背景敏感的峰，实际建模时可比较遮挡该段的结果。

- **Göschl 等：BPLC–CHTT 网络**：[TU Wien v2 数据](https://doi.org/10.48436/hpa43-sqq64) CC BY 4.0，[论文](https://doi.org/10.1038/s41467-025-64092-9) 和 [补表 3](https://pmc-oa-opendata.s3.amazonaws.com/PMC12528444.1/41467_2025_64092_MOESM1_ESM.pdf)。用 v2 工作簿原始 ATR-IR 工作表 J:K（80 °C 晶态、未额外后固化、重复测量 2），对同配方和加工状态的首次 DSC 升温。Tg 17 °C，Tm 143 °C。不同温度和不同后固化条件不另计。

- **Morozov 等补实测 Tg**：原文 [Figure 3](https://pmc-oa-opendata.s3.amazonaws.com/PMC6806451.1/gr3.jpg) 数字标签把未磺化的 HPPhNB 和酸型 SHPPhNB Tg 分别标为 43.78 与 70.93 °C；只读作者标注，不由图片描点。二者分别配 Figure 2a,b 的原始数值红外。换反离子不计。
- **Göschl 等的 LCM 系列**：[原工作簿](https://doi.org/10.48436/9d7a0-wqh32) CC BY 4.0，[论文预印本](https://doi.org/10.26434/chemrxiv-2024-h62w7)。五种网络使用明确不同的共价交联组分，同一网络只换比例不另计。FTIR 至 515–4000 cm⁻¹，配同名配方实测储能模量。TEMPIC、TMPMP 和 ETTMP 网络的 Tg 从第二次升温的公开数字热流曲线重算中点；三条在基线区间平移 ±3 °C 时的差异均低于 1 °C。将 DSC 派生值与 DMA 区分。ETTMP 组成不完全明确，只计总量和放宽口径。CHTT 和 CHTT+ETTMP 的 DSC 台阶不足，未填 Tg。

- **Anagwu 等**：[Figshare v3](https://doi.org/10.6084/m9.figshare.26196461.v3)；[DataCite 许可登记](https://api.datacite.org/dois/10.6084/m9.figshare.26196461.v3)明确为 CC BY 4.0。核对 `polyBHDS-a` 固化列与 `10°C per min postcure` 原始 DSC 列；[作者预印本图 2](https://doi.org/10.26434/chemrxiv-2023-c4dgb)给出固化材料 Tg 155 °C。论文 §2.1 和 Scheme 1 给出明确小分子组分。

- **Behroozi Kohlan 等**：[数值归档](https://doi.org/10.5281/zenodo.10996743)，CC BY 4.0，[论文](https://doi.org/10.1016/j.carbpol.2024.122173)。原始 ASC 对应两种不同共价键网络，取同名未自愈参考样的 Discovery HR-2 平行板初始时间扫描，37 °C、10 Hz 的 G′；以 OpenReadout 0.4.0 换算并取这 20 个点的中位数。红外和流变按配方对齐，未声称同一试件，无 DSC Tg。

- **供体–受体系列**：[源工作簿](https://doi.org/10.6084/m9.figshare.31288396.v1)，CC BY 4.0；[论文](https://doi.org/10.1038/s41467-026-69788-0)与[补充材料](https://pmc-oa-opendata.s3.amazonaws.com/PMC13315617.1/41467_2026_69788_MOESM1_ESM.pdf)。三种不同的巯基供体均是结构精确并单独表征的分子，不是商业聚合物型混合原料。用补图 39、40 和正文图 3c 各自产物列的实测数值谱，与图 3d 和补表 5 的 DSC Tg 及 TGA 值按材料名对应。

- **CO₂ 衍生交联材料**：[Figshare 工作簿](https://doi.org/10.6084/m9.figshare.30476813.v1)，CC BY 4.0；[论文](https://doi.org/10.1038/s41467-026-70046-6) Fig. 3。以相同聚合物标签配数值 FTIR 与作者明确标注的 DSC Tg。
- **超支化聚酰亚胺**：[原工作簿](https://pmc-oa-opendata.s3.amazonaws.com/PMC13454631.1/41467_2026_74830_MOESM3_ESM.xlsx)、[补充材料](https://pmc-oa-opendata.s3.amazonaws.com/PMC13454631.1/41467_2026_74830_MOESM1_ESM.pdf)；与[论文](https://doi.org/10.1038/s41467-026-74830-2)图 S1、S14 核对，只取 PI-L 与不同化学构成的 PI-LB4。保留 CC BY-NC-ND 4.0 作者工作簿原样，公开特征不发布派生结果。

- **Ma 等聚酰亚胺纤维**：[原始档案](https://doi.org/10.17632/djp2fs8x64.1) CC BY-NC 3.0；取三组亚胺化态。分别按 PPD=POP-0%、ODA=POP-100%、ODA/PPD=POP-20% 连接原始 TGA，计算 10% 失重温度，不把分解热流当 Tg。

- **五种聚芳基硫醚**：[原始工作簿](https://doi.org/10.5281/zenodo.8116794) CC BY 4.0；[论文](https://doi.org/10.1021/jacs.1c09884) 和[补充材料](https://pmc-oa-opendata.s3.amazonaws.com/PMC8704200.1/ja1c09884_si_001.pdf)。入库 P1–P5 as synthesized；谱来自 FiguresS16toS22，面积见 Table S12，Td10 从 FigureS38 的氮气实测质量曲线计算。

- **PEI 与共价交联 PEI**：[Figshare 原数据](https://doi.org/10.6084/m9.figshare.33439756.v1)，[登记的 CC BY 4.0](https://api.datacite.org/dois/10.6084/m9.figshare.33439756.v1)；[论文](https://doi.org/10.1038/s41467-026-78724-1)。S11 数值红外、S17 DSC 原始曲线及 Figure 2g 精确 Tg 对应。原始 Ultem 1000 的 [生产商专利表 1](https://patents.google.com/patent/EP4444786B1/en) 明确 BPADA–mPD；交联网络不作为严格三项。

- **轮烷硫醇–烯聚合物**：[Yang 等论文](https://doi.org/10.1038/s41467-022-34286-6)、[数值工作簿原包](https://pmc-oa-opendata.s3.amazonaws.com/PMC9636211.1/41467_2022_34286_MOESM3_ESM.zip)、[补充材料](https://pmc-oa-opendata.s3.amazonaws.com/PMC9636211.1/41467_2022_34286_MOESM1_ESM.pdf)，均据材料编号配对。原工作簿 Fig.S16/S17 对应正式补充材料图 S18/S19。MIN-1、MIN-4、MIN-7 和 Control 的合成组分不同，保留四条严格配对。

- **纯 PPZ**：[Zhu 等论文](https://doi.org/10.1038/s41467-023-40394-8)、[Source Data](https://pmc-oa-opendata.s3.amazonaws.com/PMC10394022.1/41467_2023_40394_MOESM6_ESM.xlsx)；数值谱和 DSC 按 PPZ 同编号相连，配上可复用的重复单元 PSMILES。
- **螺旋嵌段聚肽**：[Chen 等论文](https://doi.org/10.1038/s41467-025-57784-9)、[原版工作簿](https://pmc-oa-opendata.s3.amazonaws.com/PMC11897142.1/41467_2025_57784_MOESM3_ESM.xlsx)；Figure 2c 全谱、Figure 2d 二次 DSC、Figure 1 单体对应。CC BY-NC-ND，只链接不变的原版数据。

- **PAOM-4**：[论文](https://doi.org/10.1038/s41467-025-64664-9)、[原始工作簿](https://pmc-oa-opendata.s3.amazonaws.com/PMC12583453.1/41467_2025_64664_MOESM3_ESM.xlsx)。PAOM-4 原始 ATR-FTIR 与 DSC Tg 55 °C 确认可配对；三种单体明确。同单体仅改用量的 PAOM-1/2/3 不另计。 CC BY-NC-ND 4.0，不重发原文件或派生图。
- **SS-CLCE**：[论文](https://doi.org/10.1038/s41467-025-67905-z)、[原始工作簿](https://pmc-oa-opendata.s3.amazonaws.com/PMC12855833.1/41467_2025_67905_MOESM8_ESM.xlsx)。SS-CLCE 用光固化后的全谱和实测 DSC Tg −12.2 °C 配对；不把未固化低聚物或热老化时间当新材料。四种单体明确。 CC BY-NC-ND 4.0，不重发原文件或派生图。

- **He 等纯 PHB**：[论文](https://doi.org/10.1002/adsu.202500294)、[UNSW 原始数据](https://doi.org/10.26190/unsworks/30908) CC BY 4.0。按纯粉末参考样配对数值 FTIR 和 DSC Tg −3.06 °C；接枝样品不进入严格数。

- **Liguori 等无填料 DOM–MVL/MEu 交联膜**：[论文](https://doi.org/10.1016/j.jiec.2026.04.045)、[AMS Acta 原始数据](https://doi.org/10.6092/unibo/amsacta/8895) CC BY 4.0。原始 Films.csv 的 Pristine 数值列与 DSC 首次升温 Tg（约 51 °C）按配方对齐。

- **Gilhooly-Finn 等线性端羟基 PDMS**：[论文](https://doi.org/10.1039/d4lp00163j)、[UCL 原始数据](https://doi.org/10.5522/04/26371144.v1)，CC BY-NC-SA 4.0。只收未交联未共混的 LPDMS-OH；FTIR、DSC 同名，Tg −124 °C 取自补表 S6。

- **Ura 等双酚 A 型聚碳酸酯纤维**：[数值数据](https://doi.org/10.5281/zenodo.23808798) CC BY 4.0。PC+ specimen 1 的全谱与 DSC 同编号；结构对应该研究使用的 [链结构图](https://doi.org/10.1021/acsnano.1c01437)。

- **Ioannidis 等：PEAz 与线性 PLLA**：[论文](https://doi.org/10.1039/D5MA00014A)，[FTIR 与 DSC 源工作簿](https://doi.org/10.5281/zenodo.15235199)，CC BY 4.0。用纯 PLLA 的完整配对替换 Staiano 的旧线性对照；原始报告不混合标签。

- **Lathira 等纯 PBS**：[实测数值红外](https://doi.org/10.5281/zenodo.15181676) CC BY 4.0，配[论文](https://doi.org/10.1002/pen.27203)原文报告的同一纯对照 DSC Tg（约 −35 °C）和 Tm（112.8 °C）。

- **Brodie 等支化 PEIE**：[St Andrews 原档案](https://doi.org/10.17630/b31cd4a0-ad35-439d-a14c-e5a9e1ad4d48) CC BY，Entry 1 的数值 ATR 和[论文](https://doi.org/10.1038/s41467-024-50403-z)补充信息同编号 DSC Tg（−8.2 °C）；只收录一个乙醇胺聚合物代表。

- **McLuskie 等水溶性聚脲**：[St Andrews 数据档案](https://doi.org/10.17630/36c115ac-4dbb-4a87-a3e9-c042f8f1a91e) CC BY 4.0；按 Key.docx 的 CNB139 ↔ 表 S1 Entry 14 核对同一材料实测 FTIR 与 [DSC Tg −20.2 °C](https://doi.org/10.1039/D3CY00284E)。

- **Karimi 等纯 PCL**：[数值红外和 DSC 原档案](https://doi.org/10.17632/777jmn49br.1) CC BY 4.0；[正文 Table 1 和 Fig. S4A](https://doi.org/10.1021/acsomega.6c05235)校对纯 PCL 对照的首次升温 DSC，Tg −51.4 ± 0.7 °C，不从混合物移用数据。
