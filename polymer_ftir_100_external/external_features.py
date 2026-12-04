"""Generate the external-source molecular feature cache using the exact 5_latent 1a algorithms."""
import argparse, hashlib, importlib.util, json
from pathlib import Path
import numpy as np, pandas as pd, torch

HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-1a',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    z=p.parse_args()
    assert hashlib.sha256(z.checkpoint.read_bytes()).hexdigest()=='ef43577f2c26c47ea7a795319696b402e3430ff882a65c5fd3415f316e4b3b05', 'Not the Bath 1a checkpoint'
    spec=importlib.util.spec_from_file_location('original_stage1a',z.source_1a)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    rows=json.loads((HERE/'sources/pasz_2025/records.json').read_text())
    ids=np.arange(1,len(rows)+1); smi=[r['smiles'] for r in rows]
    meta=pd.DataFrame({'Item':ids,'Polymer':[r['name'] for r in rows],'SMILES':smi})
    ref=mod._raw_helpers()
    rd,status=mod._rdkit_helpers().chem_features(ref,meta,np.array(list(map(str,ids))),True)
    assert len(rd)==10
    R=np.column_stack(list(rd.values()))
    torch.set_num_threads(1)
    P,enc=mod._encoder_helpers().tensor_embeddings(HERE,meta,z.checkpoint,'cpu',64,'indexed')
    assert not enc['failed_polymer_ids'] and enc['oov_tokens_total']==0
    from types import SimpleNamespace
    cfg=SimpleNamespace(seed=40,threads=1,n_conformers=10,max_iters=2000,embed_attempts=100,embed_timeout=20,max_atoms=600,retry_rounds=2,coord_step=.01)
    G,T,audit=mod.fresh_chain(cfg,HERE,np.array([r['key'] for r in rows]),smi,
         (mod._chain_generation_helpers(),mod._chain_geometry_helpers(),mod._chain_topology_helpers(),mod._chain_recovery_helpers()))
    def clean(v):
        return [float(x) if np.isfinite(x) else None for x in v]
    result={r['key']:{'rdkit':clean(R[i]),'polymer':clean(P[i]),'chain':clean(np.r_[G[i],T[i]])} for i,r in enumerate(rows)}
    enc.pop('checkpoint_path',None)
    (HERE/'sources/pasz_2025/features.json').write_text(json.dumps({
        'algorithm_sha256':hashlib.sha256(z.source_1a.read_bytes()).hexdigest(),
        'rdkit_names':list(rd), 'encoder':enc,'chain_audit':audit,'features':result},indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
