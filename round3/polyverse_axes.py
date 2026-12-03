"""Experiment-only external permeability / diffusivity / solubility chemistry priors."""
import sys,argparse,hashlib
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'round2')]
import pandas as pd
import numpy as np
from rdkit import rdBase
from threadpoolctl import threadpool_limits
from prepare_external import Bath, molecule,capped,key
from data import load,neighborhood
from audits import old_modules,dump
import transfer_prior as tp
import confirm_transfer as ct
import weighted_fusion as wf
PROPS=('p_exp_CO2','d_exp_CO2','s_exp_CO2')
def pp(path,source):
    aa=Bath(source/'2_spec_stage1_reproduction/data/bath1709/Dataset.csv',
            source/'5_latent_1a_outputs/5_latent_1a_data_space_audit.json')
    d=pd.read_csv(path);sets={}; summary={}
    for prop in PROPS:
        z=d[d.property.eq(prop)].copy();v=pd.to_numeric(z.value,errors='coerce');vv=pd.to_numeric(z.unscaled_value,errors='coerce')
        good=np.isfinite(v)&np.isfinite(vv)&(vv>0); z=z[good];v=v[good];vv=vv[good]
        assert np.allclose(v,np.log10(vv),atol=1e-6,rtol=0), 'native log10 mismatch'
        ext={};reasons={}
        for row in z.itertuples(index=False):
            with rdBase.BlockLogs():
                m=molecule(row.p_csmiles)
                if m is None:m=molecule(row.smiles_string)
            if m is None: why='unparseable'
            else:
                m2=capped(m)
                why=(aa.screen(m,'',.70) or (aa.screen(m2,'',.70,cap=True) if m2 is not None else 'uncappable'))
            if why:reasons[why]=reasons.get(why,0)+1;continue
            ext.setdefault(key(m),[]).append(row.value+(10 if prop=='p_exp_CO2' else 0))
        sets[prop]=(list(ext),np.array([np.median(v) for v in ext.values()]))
        summary[prop]={'rows_numeric':len(z),'kept_unique':len(ext),'excluded':reasons,
          'native_units':'log10 Barrer' if prop.startswith('p_') else ('log10(cm2/s)' if prop.startswith('d_') else 'log10[cc/(cc cmHg)]')}
    return sets,summary
def pick_axes(X,y,g,w,names,mods,priors,seeds):
    strengths=[0,.25,.5,.75,1.]
    fscale=[0,.25,.5]
    # Freeze earlier assay's coefficient grids and test source variants in the same validation.
    runs={};preds={}
    for k,v in priors.items():
        r,p=ct.run(X,y,g,w,mods,v,seeds=seeds,with_fine=True)
        runs[k]=r
        preds[k]=p
    return runs,preds
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--external',type=Path,required=True);p.add_argument('--polyverse',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('round3'));a=p.parse_args()
    X,y,g,ids,w,names,_=load(a.source);mods=old_modules(a.source);cg,_=neighborhood(g)
    datasets,audit=pp(a.polyverse,a.source);ext=ct.get_ext(a.external)
    base=dict(zip(*ext)); new=dict(zip(*datasets['p_exp_CO2']))
    combine=lambda k:np.median([s[k] for s in [base,new] if k in s])
    u=sorted(set(base)|set(new));both=(u,np.array([combine(k) for k in u]))
    r={'source_URL':'https://github.com/Ramprasad-Group/polyVERSE/blob/478bb8b6eb399d9359fb5bfed3c894e5ed745045/Other/Gas_permeability_solubility_diffusivity/master_transport_2025_08_13.csv',
       'source_sha256':hashlib.sha256(a.polyverse.read_bytes()).hexdigest(),'audit':audit,'same_graph_overlap_between_Yang_and_PolyVERSE':len(set(base)&set(new)),
       'interpretation':'External experiment labels only. Filtered against the entire Bath table by exact, capped and Morgan (no per-record original paper metadata); source overlaps across literature are not ruled out. D + S is a training prior, never uses measured D or S at Bath prediction time.'}
    with threadpool_limits(1):
        b0,v=tp.train_prior(ext,g); b1,p0=tp.train_prior(datasets['p_exp_CO2'],g); b2,w0=tp.train_prior(both,g)
        D,md=tp.train_prior(datasets['d_exp_CO2'],g);S,ms=tp.train_prior(datasets['s_exp_CO2'],g)
        r['pretrain']={'Yang':v,'PV':p0,'Yang_PV_graphmedian':w0,'D':md,'S':ms}
        pri={'Yang':b0,'PV_permeability':b1,'Yang_plus_PV_graphmedian':b2,'diffusivity':D,'D_plus_S':D+S+10.}
        for label,h in [('canonical',g),('chemical',cg)]:
            R,P=pick_axes(X,y,h,w,names,mods,pri,ct.FRESH)
            r[label]=R; print(label,{k:[round(R[k]['metrics'][q]['mean_R2'],4) for q in ('select_prior','select_prior_fine')] for k in R},flush=True)
    dump(a.out/'polyverse_results.json',r)
if __name__=='__main__':main()
