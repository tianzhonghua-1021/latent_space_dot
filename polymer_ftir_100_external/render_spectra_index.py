"""Plot one measured spectrum per material and build the public README index."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import html
import json
from pathlib import Path
import re
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from build_dataset import C, HERE, spectrum

START = "<!-- SPECTRA_INDEX_START -->"
STOP = "<!-- SPECTRA_INDEX_END -->"
PNG_DIR = "spectra_png"
LABEL = {
    "Tg": "Tg（DSC）", "Tg_hard_domain": "Tg（DSC，硬段）", "Tg_DMA": "Tg（DMA）",
    "Tm": "Tm", "Tm_PEO_segment": "Tm（PEO 段）", "Tm_PA_segment": "Tm（PA 段）",
    "Tc_peak_cooling_5Kmin": "Tc（冷却 5 K/min）",
    "Td_onset": "分解起始温度", "Td5": "Td₅", "Td10": "Td₁₀", "Td50": "Td₅₀",
    "BET_surface_area": "BET 比表面积", "ionic_conductivity": "离子电导率",
    "tensile_modulus": "拉伸模量", "tensile_strength": "拉伸强度",
    "oxidation_induction_time": "氧化诱导时间", "swelling_4h": "4 h 溶胀",
    "swelling_equilibrium": "平衡溶胀", "storage_modulus_near_25C": "储能模量（约 25 °C）",
    "storage_modulus_initial_timesweep": "储能模量（原始时间扫描初段）",
    "Mn": "Mₙ", "Mw": "Mw", "Mz": "Mz",
}
TEMP = {"Tg", "Tg_DMA", "Tg_hard_domain", "Tm", "Tm_PA_segment", "Tm_PEO_segment"}

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def plain(s):
    return html.escape(str(s), quote=True).replace("|", "&#124;").replace("\n", " ")

def slug(s):
    return re.sub(r"[^a-zA-Z0-9._-]", "-", s.replace(":", "--"))

def show_property(r):
    k, v, unit = r["property"], r["value"], r["unit"]
    if k in TEMP and unit == "K":
        v = f"{float(v)-273.15:.2f}".rstrip("0").rstrip(".")
        unit = "°C"
    unit = {"degC": "°C", "m2/g": "m²/g", "S/cm": "S/cm"}.get(unit, unit)
    return plain(f"{LABEL.get(k, k)} {v} {unit}".rstrip())

def y_label(unit):
    low = unit.casefold()
    if "absorbance" in low:
        return "Absorbance (a.u.)"
    if "transmittance (fraction)" in low:
        return "Transmittance (fraction)"
    if "%t" in low or "percent transmittance" in low:
        return "Transmittance (%)"
    if "transmittance" in low:
        return "Transmittance (original scale)"
    return "IR intensity (original scale)"

def save_png(dest, xy, unit, identifier, title, archive, restricted=False):
    x, y = xy.T
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9}):
        f, ax = plt.subplots(figsize=(6.2, 3.2), dpi=125, layout="constrained")
        f.set_layout_engine("constrained", h_pad=0.09, w_pad=0.09)
        ax.set_facecolor("#fafbfe")
        f.patch.set_facecolor("white")
        ax.plot(x, y, color="#3C5488", lw=1.02, solid_joinstyle="round")
        ax.set_xlim(max(4000, x.max()), min(400, x.min()))
        ax.set_xlabel(r"Wavenumber (cm$^{-1}$)")
        ax.set_ylabel(y_label(unit))
        ax.xaxis.set_major_locator(MaxNLocator(8))
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.grid(axis="y", alpha=.17, color="#8491B4")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title("\n".join(textwrap.wrap(title, 64)), loc="left", fontsize=10, fontweight="bold")
        readout = f"{identifier}  |  {len(x):,} measured points  |  {x.min():.0f}–{x.max():.0f} cm⁻¹"
        if restricted:
            readout += "  |  local noncommercial copy"
        f.suptitle(readout, x=.03, ha="left", fontsize=8, color="#41546d")
        f.savefig(dest, dpi=125, metadata={"Source": archive, "Material": identifier,
                                           "Description": f"Measured FTIR/IR; {unit}; no interpolation in plot."},
                  pil_kwargs={"optimize": True})
        plt.close(f)

def index(emit_readme=False, private_root=None):
    p = HERE / "data"
    materials = read_csv(p / "materials.csv")
    spectra = {r["polymer_id"]: r for r in read_csv(p / "spectra.csv")}
    properties = defaultdict(list)
    for row in read_csv(p / "properties.csv"):
        properties[row["polymer_id"]].append(row)
    evidence = json.loads((HERE/"sources/tg_identity_evidence.json").read_text(encoding="utf-8"))
    audit = json.loads((p/"audit.json").read_text(encoding="utf-8"))
    record_by_uid = {}
    for study, *_ in C:
        src = HERE / "sources" / study
        for record in json.loads((src/"records.json").read_text(encoding="utf-8")):
            uid = study+":"+record["key"]
            record_by_uid[uid] = (src, record)
    ids = {m["polymer_id"] for m in materials}
    assert ids == set(spectra) == set(properties) == set(record_by_uid)
    assert len(ids) == len(materials) == audit["verified"]
    assert len(ids) == len({slug(uid) for uid in ids})
    restricted = set(audit["ftir_feature_rows_local_noncommercial_only"])
    assert restricted == {uid for uid,(src,r) in record_by_uid.items() if r.get("local_derivatives_only")}
    public = HERE / PNG_DIR
    out = private_root if private_root is not None else public
    out.mkdir(exist_ok=True, parents=True)
    rows = [START, "", "## 逐条光谱图、物性和结构",
            "", f"共 **{len(ids)} 种非 Bath 聚合物**；{len(ids)-len(restricted)} 张公开 PNG，另 {len(restricted)} 条因许可只链接原始数据。点缩略图看大图。横轴高波数在左；曲线来自各自的原始数值点，不平滑、不补齐仪器未覆盖的波数，纵轴按归档可确认的强度单位标注，不能把跨来源的峰高直接当成同标尺比较。五条芳基硫醚谱保留作者文件里的零透过率点；生成吸光度特征时，这些点按缺失处理，不假定峰高。每张图遵循原数据许可，部分仅限非商业使用。",
            "",
            "物性列列出该材料已入库的全部实测标签；温度统一展示为 °C，DSC 和 DMA 分开写。结构列优先用已核实的重复单元 PSMILES，其次用已登记的单体 SMILES（如有），否则列聚合物名称或已核实的单体/组分名称，不猜结构。方法、样品编号和更精确的原文件位置在 [光谱索引](data/spectra.csv)、[物性原表](data/properties.csv) 和 [Tg / 结构证据表](data/tg_structure_cohort.csv)。",
            "",
            "自行复画：在本目录安装 `requirements.txt` 后，`python render_spectra_index.py --update-readme` 更新公开 PNG 和此表。许可仅允许本地派生的条目，可用 `python render_spectra_index.py --local-only-out <仓库外的目录>` 在本地做非商业分析（请勿分发生成的限制图）。",
            "",
            "| 材料及样号 | FTIR / IR 光谱 | 实测性质标签 | 聚合物表示 |",
            "|:--|:--|:--|:--|"]
    for m in materials:
        uid = m["polymer_id"]
        s = spectra[uid]
        src, r = record_by_uid[uid]
        fn = slug(uid)+".png"
        relative = f"{PNG_DIR}/{fn}"
        if private_root is not None or uid not in restricted:
            xy, unit = spectrum(src/r["file"], r)
            assert len(xy) == int(s["n_points"])
            save_png(out/fn, xy, unit, uid, m["name"], s["archive"], uid in restricted)
        if uid in restricted:
            remote_label = '原始数据压缩包' if r.get('ftir_format')=='author_csv_percent_t_nd' else '原始工作簿'
            cell = (f'[{remote_label}]({r["remote_original_url"]}) · 不发派生图' if r.get("remote_original_url")
                    else f'[原始谱文件]({s["file"].split("#",1)[0]})<br>[原始档案]({s["archive"]}) · 不发派生图')
        else:
            cell = f'<a href="{relative}"><img src="{relative}" width="205" alt="{plain(uid)} FTIR"></a><br>[数值来源]({s["archive"]})'
        e = evidence.get(uid, {})
        if m["repeat_smiles"]:
            desc = f'重复单元 PSMILES：<code>{plain(m["repeat_smiles"])}</code>'
        elif e.get("monomer_smiles"):
            val = e["monomer_smiles"]
            vals = val if isinstance(val,list) else [val]
            desc = "单体 SMILES：" + "<br>".join(f"<code>{plain(v)}</code>" for v in vals)
        elif e.get("names"):
            desc = ("已知组分（含聚合物型或商业原料）：" if e.get("named_polymeric_precursor_only")
                    else "聚合物名称／结构依据：") + plain(e["names"])
        else:
            desc = "聚合物名称：" + plain(m["name"])
        ptext = "<br>".join(show_property(v) for v in sorted(properties[uid],key=lambda r:(not r["property"].startswith(("Tg","Tm","Tc")),r["property"])))
        rows.append(f'| {plain(m["name"])}<br><code>{plain(uid)}</code> | {cell} | {ptext} | {desc} |')
    rows.extend(["", STOP])
    if emit_readme:
        readme = HERE / "README.md"
        body = readme.read_text(encoding="utf-8")
        progress = (f"**外部库：{audit['verified']} 种，Bath = {audit['bath_rows']}。"
                    f"同时满足数值 FTIR/IR、实测 DSC Tg、明确结构：{audit['goal_count']}/{audit['goal']} 种。** "
                    "停表条件是严格条目超过 100；其他实测物性另列，不计入严格目标。[外部 Tg Atlas](../external_tg_atlas/README.md) 用早期版本做过子集验证，未重跑本表所有材料。")
        body = re.sub(r"^\*\*(?:进度|外部库)：.*$", lambda _: progress, body, count=1, flags=re.M)
        section = "\n".join(rows)
        if START in body:
            assert body.count(START)==body.count(STOP)==1
            i,j=body.index(START),body.index(STOP)+len(STOP)
            body=body[:i]+section+body[j:]
        else:
            anchor = "\n## 有多少材料"
            assert anchor in body
            body=body.replace(anchor,"\n"+section+"\n"+anchor,1)
        readme.write_text(body, encoding="utf-8")
    print(f"{len(ids) if private_root else len(ids)-len(restricted)} PNG, {len(ids)} index rows; {len(restricted)} with local-only derivatives")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--update-readme", action="store_true", help="Refresh the public PNGs and README Markdown.")
    group.add_argument("--local-only-out", type=Path, help="Render all, including restricted material, outside this repository for local noncommercial use only.")
    a=parser.parse_args()
    if a.local_only_out:
        private=a.local_only_out.resolve()
        repo=next((p for p in (HERE,*HERE.parents) if (p/".git").exists()), HERE)
        if private.is_relative_to(repo):
            parser.error("The private output directory must be outside the Git repository.")
        index(private_root=private)
    else:
        index(emit_readme=True)

if __name__ == "__main__":
    main()
