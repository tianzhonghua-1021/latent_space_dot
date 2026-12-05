"""Assemble verified non-Bath spectra and measured properties. No Bath inputs."""
from __future__ import annotations
import argparse, csv, hashlib, json, re, zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from rdkit import Chem
from fine_ftir import BANDS, FEATURES, FULL, extract

HERE=Path(__file__).resolve().parent
C=[
 ('pasz_2025','https://doi.org/10.5281/zenodo.18923448','https://doi.org/10.3390/ma18174040','DSC, second heating, 10 K/min'),
 ('diepenbroek_2025','https://doi.org/10.4121/c4b36806-f5de-49c3-85c1-3601b4163e4d.v1','https://doi.org/10.1016/j.polymer.2024.127934','DSC, mean of two experimental Tg determinations'),
 ('benes_2026','https://doi.org/10.5281/zenodo.21096098','https://doi.org/10.1021/acspolymersau.6c00063','DSC inflection, second heating, 10 K/min'),
 ('bella_2021','https://doi.org/10.5281/zenodo.14748633','https://doi.org/10.1021/acssuschemeng.1c01882','DSC, Tg values as reported in article thermograms'),
 ('hubina_2024','https://doi.org/10.5281/zenodo.13384465','https://doi.org/10.1039/D4RA06443G','DSC, second heating, 10 K/min, in N2'),
 ('glosz_2022','https://doi.org/10.17632/2yrw73rwpn.1','https://doi.org/10.1016/j.eurpolymj.2021.110878','DSC, instrument-reported ISO midpoint'),
 ('pellis_2020','https://doi.org/10.15124/73d14ed1-52b1-4a0f-bf32-0b4766e81bf8','https://doi.org/10.1016/j.eurpolymj.2020.109680','DSC; 5 K/min under N2, article and supplementary Table 2'),
 ('kulyabin_2026','https://doi.org/10.17630/32a82d0d-e1f0-4f02-9758-799e8b1ec826','https://doi.org/10.1002/anie.202521838','DSC, heating after heat/cool cycle to erase thermal history, 10 K/min under N2'),
 ('saini_2025','https://doi.org/10.17630/15c7c187-a8d6-42db-abea-c5df539e14e6','https://doi.org/10.1021/acssuschemeng.5c00886','NETZSCH DSC glass transition midpoint, 10 K/min under N2'),
 ('lozano_2026','https://doi.org/10.17630/1055803e-69dd-42f1-a3e0-d0fdd75983a1','https://doi.org/10.1002/anie.202525705','DSC 204 Phoenix, heat/cool/heat, 10 K/min under N2 (Supporting Information)'),
 ('schweng_2025','https://doi.org/10.5281/zenodo.16572485','https://doi.org/10.1039/D5GC03906A','DSC'),
 ('morozov_2019','https://doi.org/10.17632/wcx58k2rp2.1','https://doi.org/10.1016/j.dib.2019.104626','DSC, manufacturer-annotated inflection, 10 K/min under N2'),
 ('bhuyan_2023','https://doi.org/10.17632/6f2cgkv86x.1','https://doi.org/10.3390/gels9050426','DSC'),
 ('cheng_2019','https://doi.org/10.5061/dryad.7q704rn','https://doi.org/10.1098/rsos.190196','DSC, second heating inflection/mid-transition, 5 K/min under N2'),
 ('zeng_2026','https://doi.org/10.17632/bh85967jdz.1','','not applicable'),
 ('anisko_2025','https://doi.org/10.5281/zenodo.18946029','https://doi.org/10.1021/acsomega.5c00636','DSC'),
 ('staiano_2026','https://doi.org/10.5281/zenodo.21451752','','DSC'),
 ('bai_2018','https://doi.org/10.17632/fhrypr7rdv.1','','DSC'),
 ('florekova_2026','https://doi.org/10.5281/zenodo.18196625','https://doi.org/10.1016/j.seppur.2025.135107','DSC, second heating, 15 K/min'),
 ('lu_2026','https://doi.org/10.17632/bgsfv5w7sr.1','','DSC, instrument ISO midpoint (Tg) or second-heating peak (Tm), 10 K/min'),
 ('kulyabin_2025_polyamides','https://doi.org/10.17630/b07996e5-71c7-4c7d-a9c2-f39fc07172ca','https://doi.org/10.1021/acs.macromol.5c02730','DSC, 10 K/min under N2 after initial heat/cool cycle'),
 ('gamberini_2026','https://doi.org/10.6092/unibo/amsacta/8384','https://doi.org/10.1021/acs.macromol.6c00678','DSC, second heating after quench, 20 K/min under N2'),
 ('konieczkowska_2024','https://doi.org/10.18150/3B7ZZS','https://doi.org/10.1038/s41598-024-59704-1','DSC under nitrogen; article Table 1'),
 ('du_2025','https://doi.org/10.5683/SP3/YFANDE','https://doi.org/10.3390/polym17233125','DSC, second heating half-height at 10 K/min under N2'),
 ('du_myrcene_2025', 'https://doi.org/10.5683/SP3/0ZYXDP', 'https://doi.org/10.1002/pi.6767', 'DSC second heating, 15 K/min under nitrogen, half-height analysis (TRIOS)'),
 ('cowger_2024', 'https://doi.org/10.5281/zenodo.7772572', 'https://doi.org/10.1007/s00216-024-05127-w', 'HPU Polymer Kit 1.0 DSC (TRIOS); run parameters unavailable in public sample metadata'),
 ('goeschl_2025','https://doi.org/10.48436/hpa43-sqq64','https://doi.org/10.1038/s41467-025-64092-9','DSC, first heating; Supplementary Note 4 and Table 3'),
 ('goeschl_lcm_2024','https://doi.org/10.48436/9d7a0-wqh32','https://doi.org/10.26434/chemrxiv-2024-h62w7','DSC second heating, 10 K/min; recomputed half-height of step in measured raw curve'),
 ('anagwu_2025','https://doi.org/10.6084/m9.figshare.26196461.v3','https://doi.org/10.1016/j.reactfunctpolym.2025.106186','Dynamic DSC of cured polymer, 10 K/min; author Fig. 2'),
 ('kohlan_2024','https://doi.org/10.5281/zenodo.10996743','https://doi.org/10.1016/j.carbpol.2024.122173','Oscillatory rheology'),
 ('donor_2026','https://doi.org/10.6084/m9.figshare.31288396.v1','https://doi.org/10.1038/s41467-026-69788-0','DSC; author Fig. 3(d) and Supplementary Table 5'),
 ('zeng_co2_2026','https://doi.org/10.6084/m9.figshare.30476813.v1','https://doi.org/10.1038/s41467-026-70046-6','DSC, Netzsch DSC 214 under nitrogen at 10 K/min; author annotations Fig. 3f'),
 ('hyperpi_2026','https://pmc-oa-opendata.s3.amazonaws.com/PMC13454631.1/41467_2026_74830_MOESM3_ESM.xlsx','https://doi.org/10.1038/s41467-026-74830-2','DSC, Hitachi DSC200 under nitrogen at 10 K/min; inflection point, Supplementary Fig. S14'),
 ('ma_2019','https://doi.org/10.17632/djp2fs8x64.1','https://doi.org/10.1016/j.polymer.2018.12.047','No glass transition used; see experimental TGA label'),
 ('rivero_crespo_2021','https://doi.org/10.5281/zenodo.8116794','https://doi.org/10.1021/jacs.1c09884','No DSC Tg label; nitrogen adsorption and thermogravimetric measurements'),
 ('crosslink_pei_2026','https://doi.org/10.6084/m9.figshare.33439756.v1','https://doi.org/10.1038/s41467-026-78724-1','DSC TA Q200, nitrogen, 10 K/min, baseline step midpoint; Fig. 2g / SI Fig. S17'),
 ('yang_rotaxane_2022','https://pmc-oa-opendata.s3.amazonaws.com/PMC9636211.1/41467_2022_34286_MOESM3_ESM.zip','https://doi.org/10.1038/s41467-022-34286-6','DSC, second heating, 10 K/min under nitrogen; measured Tg labels in Fig. 3a / Supplementary Fig. 22'),
 ('zhu_ppz_2023', 'https://pmc-oa-opendata.s3.amazonaws.com/PMC10394022.1/41467_2023_40394_MOESM6_ESM.xlsx', 'https://doi.org/10.1038/s41467-023-40394-8', 'Experimental DSC TA Q200, 5 K/min; Figure 3c author label, neat PPZ'),
 ('chen_polypeptide_2025', 'https://pmc-oa-opendata.s3.amazonaws.com/PMC11897142.1/41467_2025_57784_MOESM3_ESM.xlsx', 'https://doi.org/10.1038/s41467-025-57784-9', 'Q2500 DSC, second heating half-height, 10 K/min under N2 (Fig. 2d)'),
 ('wu_paom_2025', 'https://pmc-oa-opendata.s3.amazonaws.com/PMC12583453.1/41467_2025_64664_MOESM3_ESM.xlsx', 'https://doi.org/10.1038/s41467-025-64664-9', 'NETZSCH DSC 214, heating 5 °C/min; Supplementary Fig. S13A and Table S3'),
 ('ren_ssclce_2026', 'https://pmc-oa-opendata.s3.amazonaws.com/PMC12855833.1/41467_2025_67905_MOESM8_ESM.xlsx', 'https://doi.org/10.1038/s41467-025-67905-z', 'NETZSCH DSC 3500 Sirius, heating/cooling 10 °C/min under N2; Fig. 2d'),
 ('he_phb_2025','https://doi.org/10.26190/unsworks/30908','https://doi.org/10.1002/adsu.202500294','TA Instruments Q20 DSC, second heating, 5 °C/min under N2 (Fig. 8c and section 2.4)'),
 ('liguori_2026','https://doi.org/10.6092/unibo/amsacta/8895','https://doi.org/10.1016/j.jiec.2026.04.045','TA Instruments Q2000 DSC, first heat, 20 °C/min under N2; author-reported approximate half-height Tg (Fig. 3c and text)'),
 ('gilhooly_pdms_2024','https://doi.org/10.5522/04/26371144.v1','https://doi.org/10.1039/d4lp00163j','TA DSC2500 in helium, 10 °C/min; paper Supplementary Table S6, second cooling/heating cycle'),
 ('ura_pc_2026','https://doi.org/10.5281/zenodo.23808798','https://doi.org/10.5281/zenodo.23808798','Mettler Toledo DSC 3, second heating at 10 K/min; specimen-specific measured midpoint (Table S2)'),
 ('bikiaris_peaz_2025','https://doi.org/10.5281/zenodo.15235199','https://doi.org/10.1039/D5MA00014A','PerkinElmer Pyris Diamond DSC, nitrogen, heating at 20 °C/min after melt quench (Table 2)'),
 ('lathira_pbs_2025','https://doi.org/10.5281/zenodo.15181676','https://doi.org/10.1002/pen.27203','DSC; author-reported approximate Tg of neat PBS (Section 3.5 and supporting Fig. S4)'),
 ('brodie_peie_2024','https://doi.org/10.17630/b31cd4a0-ad35-439d-a14c-e5a9e1ad4d48','https://doi.org/10.1038/s41467-024-50403-z','DSC, authors reported Entry 1 Tg, 10 K/min under nitrogen'),
 ('mcluskie_polyurea_2023','https://doi.org/10.17630/36c115ac-4dbb-4a87-a3e9-c042f8f1a91e','https://doi.org/10.1039/D3CY00284E','DSC Tg reported for Entry 14 in Table S1 footnote d'),
 ('karimi_pcl_2026','https://doi.org/10.17632/777jmn49br.1','https://doi.org/10.1021/acsomega.6c05235','Experimental first-heating DSC Tg, article Table 1 neat PCL; mean reported by authors'),
 ('aguilar_romero_pcod_2025','https://doi.org/10.13020/7fxw-6g59','https://doi.org/10.1039/D5PY00721F','Mettler Toledo DSC 1; second heating (cycle 3), author-reported Tg'),
]
GRID=np.arange(650.,3850.1,5.)
MD5={'PEF.dpt':'70a52c159d24cef7f2f0821c2caa5c0d','PBF_F.dpt':'5865f7e5be8d348a6fa1cea696380e9c','eK.dpt':'c0f509579c6555681b8fde0967aba02f'}
DPT=re.compile(r'^([+\-]?\d+\.\d+)\.([+\-]?\d+\.\d+)(?:\s*)$')
def spectrum(path, record):
    if record.get('ftir_format')=='perkinelmer_asc_t':
        with zipfile.ZipFile(path) as z:
            b=z.read(record['archive_member'])
        if hashlib.sha256(b).hexdigest()!=record['spectrum_sha256']:
            raise ValueError('Source ASC changed')
        header,values=b.decode('ascii').split('#DATA',1)
        if 'CM-1' not in header or '%T' not in header:
            raise ValueError('Wrong PerkinElmer spectrum units')
        a=np.loadtxt(values.splitlines())
        if not (a[:,1]>0).all():
            raise ValueError('Nonpositive transmittance cannot convert to absorbance')
        a[:,1]=-np.log10(a[:,1]/100.)
        unit='absorbance (dimensionless), converted from archived %T'
    elif record.get('ftir_format') in ('zip_numeric_ir','zip_abs_csv','zip_percent_t','zip_fraction_t','zip_fraction_t_raw'):
        with zipfile.ZipFile(path) as z:
            b=z.read(record['archive_member'])
        if hashlib.sha256(b).hexdigest()!=record['spectrum_sha256']:
            raise ValueError('Numeric spectrum export changed')
        a=np.loadtxt(b.decode('ascii').splitlines(),delimiter=',')
        unit='absorbance (dimensionless)'
        if record['ftir_format']=='zip_percent_t':
            invalid=a[:,1]<=0
            if invalid.any():
                if not record.get('exclude_instrument_edge_zeros') or not (a[invalid,1]==0).all() or np.any((a[invalid,0]>=GRID[0]) & (a[invalid,0]<=GRID[-1])):
                    raise ValueError('Nonpositive percent transmittance')
                a=a[~invalid]
            a[:,1]=-np.log10(a[:,1]/100.)
            unit='absorbance (dimensionless), converted from archived %T'
        elif record['ftir_format']=='zip_fraction_t':
            if not np.all((a[:,1]>0)&(a[:,1]<1.1)):
                raise ValueError('Unexpected fractional transmission range')
            a[:,1]=-np.log10(a[:,1])
            unit='absorbance (dimensionless), converted from archived fractional transmittance'
        elif record['ftir_format']=='zip_fraction_t_raw':
            if not np.all((a[:,1]>=0)&(a[:,1]<=1)):
                raise ValueError('Fractional transmittance must lie in [0,1]')
            unit='transmittance (fraction), as archived'
        elif record['ftir_format']=='zip_numeric_ir':
            unit='intensity, as archived; workbook units ambiguous'
    elif record.get('ftir_format')=='author_csv_percent_t_nd':
        if not path.is_file():
            raise FileNotFoundError('Extract the original named CSV according to its source LICENSE_SOURCES.md before requesting local-only derivatives')
        b=path.read_bytes()
        if hashlib.sha256(b).hexdigest()!=record['spectrum_sha256']:
            raise ValueError('Original spectrum changed')
        a=np.loadtxt(b.decode('ascii').splitlines(),delimiter=',')
        if a.shape!=(record['n_points'],2) or not np.all(a[:,1]>0):
            raise ValueError('Unexpected archived transmittance CSV')
        a[:,1]=-np.log10(a[:,1]/100.)
        unit='absorbance (dimensionless), locally converted from archived %T'
    elif record.get('ftir_format')=='shimadzu_txt_t':
        b=path.read_bytes()
        if hashlib.sha256(b).hexdigest()!=record['spectrum_sha256']:
            raise ValueError('Source TXT changed')
        lines=b.decode('ascii').splitlines()
        if '##XUNITS=1/CM' not in [z.strip() for z in lines[:4]] or '##YUNITS=%T' not in [z.strip() for z in lines[:4]]:
            raise ValueError('Wrong Shimadzu spectrum units')
        a=np.loadtxt(lines[4:])
        if not (a[:,1]>0).all():
            raise ValueError('Nonpositive transmittance cannot convert to absorbance')
        a[:,1]=-np.log10(a[:,1]/100.)
        unit='absorbance (dimensionless), converted from archived %T'
    elif record.get('ftir_format')=='archived_tabulated_ir':
        b=path.read_bytes()
        if hashlib.sha256(b).hexdigest()!=record['spectrum_sha256']:
            raise ValueError('Source tabulated IR changed')
        a=np.loadtxt(b.decode('ascii').splitlines())
        unit='intensity, as archived'
    elif record.get('ftir_format') in ('abs_csv','archived_csv_percent_t'):
        if record.get('spectrum_sha256') and hashlib.sha256(path.read_bytes()).hexdigest()!=record['spectrum_sha256']:
            raise ValueError('Numeric spectrum export changed')
        a=np.loadtxt(path,delimiter=',')
        unit='absorbance (dimensionless)'
        if record['ftir_format']=='archived_csv_percent_t':
            if not (a[:,1]>0).all():
                raise ValueError('Nonpositive percent transmittance')
            a[:,1]=-np.log10(a[:,1]/100.)
            unit='absorbance (dimensionless), converted from archived %T'
    elif record.get('ftir_format')=='decimal_comma_tsv':
        rows=[v.strip().split() for v in path.read_text(encoding='ascii').splitlines() if v.strip()]
        a=np.array([[float(c.replace(',','.')) for c in v] for v in rows if v!=['--','--']])
        unit='intensity, as archived'
    elif record.get('ftir_format')=='author_xlsx_offset_abs_nd':
        from openpyxl import load_workbook
        from openpyxl.utils.cell import column_index_from_string
        if hashlib.sha256(path.read_bytes()).hexdigest()!=record['source_sha256']:
            raise ValueError('Original source workbook changed')
        book=load_workbook(path,read_only=True,data_only=True)
        lo,hi=map(column_index_from_string,record['ftir_columns'].split(':'))
        rows=list(book[record['ftir_sheet']].iter_rows(min_col=lo,max_col=hi,values_only=True))
        book.close()
        if rows[:2]!=[('Wavenumber (cm-1)','Absorbance (a.u.)'),(record['workbook_label'],record['workbook_label'])]:
            raise ValueError('Wrong spectrum units or sample ID')
        a=np.asarray(rows[2:],dtype='<f8')
        if hashlib.sha256(a.tobytes()).hexdigest()!=record['spectrum_sha256']:
            raise ValueError('Unexpected named spectrum')
        a[:,1]-=record['plot_offset']
        unit='measured absorbance (a.u.); constant author plot offset removed in local derivatives'
    elif record.get('ftir_format') in ('author_xlsx_unitless_abs_nd', 'author_xlsx_pair_nd'):
        from openpyxl import load_workbook
        from openpyxl.utils.cell import column_index_from_string
        from io import BytesIO
        from urllib.request import urlopen
        url=record['remote_original_url']
        if not url.startswith('https://pmc-oa-opendata.s3.amazonaws.com/'):
            raise ValueError('Unexpected archive host')
        if path.is_file():
            blob=path.read_bytes()
        else:
            with urlopen(url,timeout=60) as response:
                blob=response.read(record.get('source_bytes',8*1024*1024)+1)
        if (record.get('source_bytes',len(blob))!=len(blob)
                or hashlib.sha256(blob).hexdigest()!=record['source_sha256']):
            raise ValueError('Original source workbook changed')
        book=load_workbook(BytesIO(blob),read_only=True,data_only=True)
        lo,hi=map(column_index_from_string,record['ftir_columns'].split(':'))
        rows=list(book[record['ftir_sheet']].iter_rows(min_col=lo,max_col=hi,values_only=True))
        book.close()
        if 'workbook_label' in record and rows[0]!=(record['workbook_label'],None):
            raise ValueError('Wrong spectrum sample')
        a=np.asarray([r for r in rows[record.get('header_rows',1):] if any(v is not None for v in r)],dtype='<f8')
        if hashlib.sha256(a.tobytes()).hexdigest()!=record['spectrum_sha256']:
            raise ValueError('Unexpected named spectrum')
        unit=record.get('raw_unit','absorbance (arbitrary units), as archived')
    elif path.suffix=='.xlsx':
        from openpyxl import load_workbook
        with path.open('rb') as f:
            book=load_workbook(f,read_only=True,data_only=True)
            sheet=book[record['ftir_sheet']]
            from openpyxl.utils.cell import column_index_from_string
            lo,hi=map(column_index_from_string,record['ftir_columns'].split(':'))
            rows=list(sheet.iter_rows(min_col=lo,max_col=hi,values_only=True))
            book.close()
        if rows[0][0]!=record['key'] or rows[2][0]!='(cm-1)':
            raise ValueError(f'Incorrect sample or axis: {path}')
        a=np.asarray(rows[3:],float);unit='absorbance (a.u.), as archived'
    elif path.suffix=='.spa':
        from spectrochempy_omnic import OMNICReader
        n=OMNICReader(str(path))
        a=np.c_[np.ravel(n.x),np.ravel(n.data)]
        if str(n.x_units).strip() not in ('cm^-1','cm-1','1/cm','cm⁻¹'): raise ValueError(f'Unknown axis {n.x_units}')
        unit=str(n.units)
    elif path.name in MD5:
        b=path.read_bytes()
        if hashlib.md5(b).hexdigest()!=MD5[path.name]:raise ValueError('Wrong source bytes')
        pairs=[DPT.fullmatch(v) for v in b.decode('ascii').splitlines() if v.strip()]
        if not all(pairs):raise ValueError('Could not decode raw DPT')
        a=np.array([m.groups() for m in pairs],float);unit='intensity, as archived'
    else:
        a=np.loadtxt(path);unit='intensity, as archived'
    a=a[np.argsort(a[:,0])]
    assert len(a)>100 and np.isfinite(a).all() and (np.diff(a[:,0])>0).all()
    return a,unit

def write(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def manual_key(smiles, alternative):
    if smiles:
        m=Chem.MolFromSmiles(smiles)
        assert m is not None
        assert sum(a.GetAtomicNum()==0 for a in m.GetAtoms())==2
        for a in m.GetAtoms():a.SetAtomMapNum(0)
        return Chem.MolToSmiles(m,isomericSmiles=False)
    assert alternative
    return alternative

def build(out, include_local_only=False):
    out.mkdir(exist_ok=True,parents=True)
    materials=[];spectra=[];properties=[];full=[];fine=[];rdkit=[];polymer=[];chain=[];local_only=[]
    for group,url,paper,method in C:
        path=HERE/'sources'/group
        R=json.loads((path/'records.json').read_text())
        f=path/'features.json'
        X=json.loads(f.read_text())['features'] if f.is_file() else {}
        for r in R:
            k=r['key']; uid=group+':'+k; smiles=r.get('smiles')
            materials.append(dict(polymer_id=uid,name=r['name'],study=group,source_item=k,repeat_smiles=smiles or '',
                      chemical_key=manual_key(smiles,r.get('chemical_identity')),structure_level='two-endpoint repeat unit' if smiles else r.get('structure_level','documented network constituents, no unique chain'),
                      pairing=r.get('pairing','same study and named material/sample; exact physical specimen not confirmed'),recipe=r.get('recipe',''),reuse_restriction=r.get('license','')))
            file=path/r['file']
            remote=r.get('remote_original_url')
            metadata_only=bool(remote and r.get('local_derivatives_only') and not include_local_only)
            if metadata_only:
                n_pts,wn_min,wn_max,unit=(r[x] for x in ('n_points','wn_min','wn_max','raw_unit'))
            else:
                a,unit=spectrum(file,r)
                n_pts,wn_min,wn_max=len(a),a[0,0],a[-1,0]
            spectra.append(dict(polymer_id=uid,file=remote or (str(file.relative_to(HERE))+(('#'+r['archive_member']) if 'archive_member' in r else '')),n_points=n_pts,wn_min=wn_min,wn_max=wn_max,
                      intensity_unit=unit,archive=url,locator=r.get('ftir_locator',file.name),sha256=r.get('spectrum_sha256') or hashlib.sha256(file.read_bytes()).hexdigest()))
            def add(name,value,unit,loc,m):
                if value is not None:properties.append(dict(polymer_id=uid,property=name,value=value,unit=unit,
                         archive=url,paper=paper,locator=loc,method=m))
            tab='Table 2' if group=='benes_2026' else 'Table 3'
            if r.get('tg_C') is not None:
                add('Tg',round(r['tg_C']+273.15,2),'K',r.get('tg_locator',f'{tab}; {k}; Tg={r["tg_C"]} °C'),method)
            if r.get('tm_C') is not None:add('Tm',round(r['tm_C']+273.15,2),'K',r.get('tm_locator',f'{tab}; {k}; Tm={r["tm_C"]} °C'),method)
            add('swelling_4h',r.get('swelling_4h_g_g'),'g/g',r.get('swelling_locator'),'4 h Q_avg')
            for q in r.get('extra_properties',[]):
                if 'bracketing_rows' in q:
                    lo,hi=q['bracketing_rows']
                    assert lo[4]>50>=hi[4] and hi[1]>lo[1]
                    assert q['value']==round(lo[1]+(50-lo[4])*(hi[1]-lo[1])/(hi[4]-lo[4]),2)
                if 'tga_bracket_index_C_pct' in q:
                    lo,hi=q['tga_bracket_index_C_pct']
                    threshold = {'Td50':50, 'Td10':90}[q['property']]
                    assert lo[2]>threshold>=hi[2] and hi[1]>lo[1] and hi[0]==lo[0]+1
                    assert q['value']==round(lo[1]+(threshold-lo[2])*(hi[1]-lo[1])/(hi[2]-lo[2]),2)
                add(q['property'],q['value'],q['unit'],q['locator'],q['method'])
            assert np.sum((GRID>=wn_min)&(GRID<=wn_max))>300
            if r.get('local_derivatives_only'):
                local_only.append(uid)
            if r.get('local_derivatives_only') and not include_local_only:
                full.append(np.full(GRID.size,np.nan))
                fine.append(np.full(len(BANDS)*len(FULL),np.nan))
            else:
                intensity=a[:,1]
                if r.get('ftir_format')=='zip_fraction_t_raw':
                    intensity=np.full(len(a),np.nan)
                    np.log10(a[:,1],out=intensity,where=a[:,1]>0)
                    intensity=-intensity
                full.append(np.interp(GRID,a[:,0],intensity,left=np.nan,right=np.nan))
                v=np.array([np.full(len(FEATURES),np.nan)
                            if np.any(~np.isfinite(intensity[(a[:,0]>=lo)&(a[:,0]<=hi)]))
                            else extract(a[:,0],intensity,lo,hi,'endpoint')[0] for lo,hi in BANDS])
                fine.append(v[:,[FEATURES.index(n) for n in FULL]].ravel())
            rdkit.append(X[k]['rdkit'] if k in X else [np.nan]*10)
            polymer.append(X[k]['polymer'] if k in X else [np.nan]*128)
            chain.append(X[k]['chain'] if k in X else [np.nan]*291)
    ids=[r['polymer_id'] for r in materials]
    assert len(ids)==len(set(ids))==len({r['chemical_key'] for r in materials})
    assert len(ids)==len(set(s['sha256'] for s in spectra))
    assert all(any(p['polymer_id']==u for p in properties) for u in ids)
    V={k:np.asarray(v,float) for k,v in dict(full_ftir=full,fine_ftir=fine,rdkit=rdkit,polymer=polymer,chain=chain).items()}
    covered=np.isfinite(V['full_ftir']).sum(1)
    assert all(n>300 or (n==0 and uid in local_only and not include_local_only) for uid,n in zip(ids,covered))
    for name,rows in [('materials.csv',materials),('spectra.csv',spectra),('properties.csv',properties)]:write(out/name,rows)
    # Keep each Tg measurement method distinct; count unique polymers, not property rows.
    evidence=json.loads((HERE/'sources'/'tg_identity_evidence.json').read_text())
    assert set(evidence)<=set(ids)
    p_by={(r['polymer_id'],r['property']):r for r in properties}
    assert len(p_by)==len(properties)
    spec_by={r['polymer_id']:r for r in spectra}
    cohort=[]
    for m in materials:
        uid=m['polymer_id']
        dsc=p_by.get((uid,'Tg'),{})
        dma=p_by.get((uid,'Tg_DMA'),{})
        if not (dsc or dma):
            continue
        e=evidence.get(uid,{})
        spec=spec_by[uid]
        tier=('repeat_unit_psmiles' if m['repeat_smiles'] else
              'named_monomers_or_precursors' if e.get('names') else 'not_resolved')
        cohort.append(dict(polymer_id=uid,name=m['name'],identity_tier=tier,
            tg_dsc_K=dsc.get('value',''),tg_dma_K=dma.get('value',''),
            repeat_psmiles=m['repeat_smiles'],monomer_or_precursor_names=e.get('names',''),
            named_polymeric_precursor_only=e.get('named_polymeric_precursor_only',False),
            identity_source=e.get('locator',dsc.get('paper') or dsc.get('archive') or spec['archive']),
            identity_note=e.get('note','Two-ended repeat unit; not a claim of experimental chain conformers.' if m['repeat_smiles'] else ''),
            spectrum_archive=spec['archive'],spectrum_locator=spec['locator'],
            dsc_locator=dsc.get('locator',''),dma_locator=dma.get('locator','')))
    write(out/'tg_structure_cohort.csv',cohort)
    def count_tg(rows):
        return {'all_tg':len(rows),**{tier:sum(r['identity_tier']==tier for r in rows) for tier in
            ('repeat_unit_psmiles','named_monomers_or_precursors','not_resolved')},
            'has_structure':sum(r['identity_tier']!='not_resolved' for r in rows),
            'named_polymeric_precursor_only':sum(r['named_polymeric_precursor_only'] for r in rows),
            'has_psmiles_or_defined_monomers':sum(r['identity_tier']!='not_resolved' and not r['named_polymeric_precursor_only'] for r in rows)}
    tg_identity_counts={'dsc':count_tg([r for r in cohort if r['tg_dsc_K']!='']),
                        'dsc_or_dma':count_tg(cohort)}
    # Each matrix uses identical row IDs; exclude all-NaN molecular blocks when training.
    np.savez_compressed(out/'features.npz',polymer_id=ids,grid_cm1=GRID,
        fine_names=[f'{lo}-{hi} {f}' for lo,hi in BANDS for f in FULL],**V)
    target=101
    qualified=tg_identity_counts['dsc']['has_psmiles_or_defined_monomers']
    a={'verified':len(ids),'goal':target,'goal_count':qualified,
       'goal_metric':'ftir_tg_structure_cohort.dsc.has_psmiles_or_defined_monomers',
       'verified_sources':len(C),'remaining':max(0,target-qualified),'bath_rows':0,
       'source_counts':dict(Counter(r['study'] for r in materials)),
       'repeat_unit_smiles':sum(bool(r['repeat_smiles']) for r in materials),
       'by_property':dict(Counter(r['property'] for r in properties)),
       'ftir_tg_structure_cohort':tg_identity_counts,
       'raw_spectra_available_for_all_rows':True,
       'ftir_feature_rows_local_noncommercial_only':local_only,
       'includes_local_only_derivatives':bool(include_local_only),
       'with_some_columns':{k:int(np.isfinite(x).any(1).sum()) for k,x in V.items()},
       'warning':'Do not score a five-view benchmark until many more independent, structure-resolved materials are available.'}
    (out/'audit.json').write_text(json.dumps(a,indent=2)+'\n',encoding='utf8')
    print(a)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE/'data')
    p.add_argument('--include-local-only',action='store_true',help='For local noncommercial analysis only; do not share generated output.')
    z=p.parse_args()
    if z.include_local_only and z.out.resolve()==(HERE/'data').resolve():
        p.error('--include-local-only requires --out pointing to a separate local output directory')
    build(z.out,z.include_local_only)
