"""Compute polymer oligomer descriptors and coarse MMFF/charge harmonic IR proxy."""
import argparse, hashlib, importlib.util, json, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import AllChem, Descriptors
from threadpoolctl import threadpool_limits

GRID=np.arange(600,3601,5.)
RD2=['MolWt','MolLogP','TPSA','NumHAcceptors','NumHDonors','NumRotatableBonds','FractionCSP3','RingCount','NumAromaticRings','NumAliphaticRings','HeavyAtomCount','LabuteASA','MolMR','BalabanJ','Kappa1','Kappa2','Kappa3','BertzCT']
def init(src):
    global GEN,GEO,TOP,REP
    RDLogger.DisableLog('rdApp.*')
    spec=importlib.util.spec_from_file_location("embed1a",next(Path(src).glob("5_latent_1a_*.py")))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    GEN,GEO,TOP,REP=[getattr(m,"_chain_"+k+"_helpers")() for k in ['generation','geometry','topology','recovery']]
def ir(m):
    m=Chem.AddHs(m);p=AllChem.ETKDGv3();p.randomSeed=40
    if AllChem.EmbedMolecule(m,p)<0:return None
    props=AllChem.MMFFGetMoleculeProperties(m)
    if props is None:return None
    ff=AllChem.MMFFGetMoleculeForceField(m,props,ignoreInterfragInteractions=True)
    if ff.Minimize(maxIts=2000)!=0:return None
    q=np.array([props.GetMMFFPartialCharge(i) for i in range(m.GetNumAtoms())])
    mass=np.repeat([a.GetMass() for a in m.GetAtoms()],3)
    z=np.array(ff.Positions());hess=[]
    for i in range(len(z)):
        e=np.zeros(len(z));e[i]=0.001
        hess.append((np.array(ff.CalcGrad(tuple(z+e)))-np.array(ff.CalcGrad(tuple(z-e))))/.002)
    h=np.array(hess); h=.5*(h+h.T)/np.sqrt(np.outer(mass,mass))
    vals,w=np.linalg.eigh(h); nu=108.591*np.sqrt(np.maximum(vals,0))
    # sqrt(1 kcal/mol / angstrom^2 / amu)/(2*pi*c)=108.59 cm^-1.
    dip=np.einsum('axk,a->xk', (w/np.sqrt(mass[:,None])).reshape(len(q),3,-1),q)
    s=(dip*dip).sum(0);ok=(nu>400)&(nu<4200)
    z=np.exp(-.5*((GRID[:,None]-nu[ok])/18)**2)@s[ok]
    return (z/max(z.max(),1e-15)).tolist() if z.max()>1e-12 else None
def row(job):
    i,k=job
    with threadpool_limits(1):
        m=Chem.MolFromSmiles(k)
        g={};counts=[]
        a=SimpleNamespace(n_conformers=10,threads=1,seed=40,max_iters=2000,embed_attempts=100,embed_timeout=20,max_atoms=600,coord_step=.01,retry_rounds=2)
        try:
            o,_=GEN.construct(k,1); s=ir(o); rd=[float(getattr(Descriptors,d)(o)) for d in RD2]
        except Exception:
            return i,None
        for n in (1,3,5):
            count=0
            try:
                r=GEN.calculate(k,n,a)
                if r.get('converged',0)<10:r=REP.repair(k,n,r,a,GEN)
                count=int(r.get('converged',0))
                u=GEO.one(r,1);v,_,_=TOP.one(GEO,r,False,1)
                for keys,vec in ((GEO.NAMES,u),(TOP.NAMES,v)):
                    for j,f in enumerate(keys):
                        g[f'N{n}_'+f]=float(vec[j]) if vec is not None and np.isfinite(vec[j]) else None
            except (RuntimeError,ValueError):
                pass
            counts.append(count)
        return i,dict(psmiles=k,spec=s,chain=g,counts=counts,rdkit=rd)
def cohort(path,number):
    # Label-free eligibility & stable ordering; no target column read.
    df=pd.read_csv(path,usecols=['PSMILES'])
    selected={}
    for i,s in enumerate(df.PSMILES):
        k,_=GEN.audit(s)
        if not k:continue
        m=Chem.MolFromSmiles(k)
        if m.GetNumHeavyAtoms()>14 or any(a.GetAtomicNum() not in [0,6,7,8,9,14,15,16,17,35] for a in m.GetAtoms()):continue
        selected.setdefault(k,int(i))
    order=sorted(selected,key=lambda k:hashlib.sha256(('atlas07-v1:'+k).encode()).hexdigest())
    print('Raw rows:',len(df),'eligible canonical repeats:',len(order),'selected:',number,flush=True)
    return [(selected[k],k) for k in order[:number]]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--number',type=int,default=260);p.add_argument('--jobs',type=int,default=6)
    a=p.parse_args();global GEN
    init(str(a.source));jobs=cohort(a.input,a.number)
    done={}
    if a.out.exists():
        for line in a.out.read_text().splitlines():
            q,z=json.loads(line); done[q]=z
    print('RDKit:',rdBase.rdkitVersion,'resume:',len(done),flush=True)
    with ProcessPoolExecutor(max_workers=a.jobs,mp_context=mp.get_context('spawn'),initializer=init,initargs=(str(a.source),)) as e, a.out.open('a',encoding='utf-8') as f:
        fs=[e.submit(row,j) for j in jobs if j[0] not in done]
        from concurrent.futures import as_completed
        for i,v in enumerate(as_completed(fs),1):
            f.write(json.dumps(v.result(),allow_nan=False)+'\n');f.flush()
            if i%10==0:print('completed',i+len(done),'of',len(jobs),flush=True)
if __name__=='__main__':main()
