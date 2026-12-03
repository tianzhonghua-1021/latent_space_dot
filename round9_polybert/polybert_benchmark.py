"""Frozen 600D polyBERT vs. original 128D encoder on unchanged R3 evaluation."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'round6')]
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ["TOKENIZERS_PARALLELISM"]="false"

from paper_transfer import tp,b,ct,pe,compare,load,neighborhood,old_modules,wf,dump,threadpool_limits
from rdkit import Chem,RDLogger
from scipy.stats import spearmanr
import numpy as np

MODEL_SHA='21cfab4a3b0599852fb8ef529a67e41632246b9256ed834938ba9b46cb24148f'
CANON_HEAD='729dfd20b0e909df7cb245ffbfa5ab2187ffbf8b'
SNAPSHOT='e7dce434fb3eff37905dc114008660e5479ca9a8'
OLD=wf.PRESETS.copy()
ADD={}
for a in ['old','new']:
    for mode in ['linear','RBF']:
        key=f'{a}_{mode}'
        ADD[key]=[('fullW',1),('chain35',.15),(key,.28)]

def encode(g,chem,v_model,v_canon):
    import torch
    import transformers
    from transformers import AutoModel,AutoTokenizer
    actual=subprocess.check_output(['git','-C',str(v_canon),'rev-parse','HEAD'],text=True).strip()
    assert actual==CANON_HEAD,actual
    sys.path.insert(0,str(v_canon.resolve()))
    from canonicalize_psmiles.canonicalize import canonicalize
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    h=pe.sha(v_model/'model.safetensors');assert h==MODEL_SHA,h
    cfg=json.loads((v_model/'1_Pooling/config.json').read_text())
    assert cfg['word_embedding_dimension']==600
    assert cfg['pooling_mode_mean_tokens'] and not any(cfg.get(k) for k in ('pooling_mode_cls_token','pooling_mode_max_tokens','pooling_mode_mean_sqrt_len_tokens','pooling_mode_weightedmean_tokens','pooling_mode_lasttoken'))
    ceiling=json.loads((v_model/'sentence_bert_config.json').read_text())['max_seq_length']
    sm=[]; failures=0
    for s in g:
        m=Chem.MolFromSmiles(s)
        assert m is not None and sum(a.GetAtomicNum()==0 for a in m.GetAtoms())==2
        # The official tokenizer sees both ends as bracketed [*] tokens.
        original=s.replace('[*]','*').replace('*','[*]')
        try:
            q=canonicalize(original)
            assert q.count('[*]')==2 and Chem.MolFromSmiles(q) is not None
        except (AssertionError,ValueError,RuntimeError,IndexError,TypeError):
            q=original;failures+=1
        sm.append(q)
    model,status=AutoModel.from_pretrained(v_model,local_files_only=True,trust_remote_code=False,
        use_safetensors=True,output_loading_info=True)
    assert model.config.model_type=='deberta-v2' and model.config.hidden_size==600
    assert not status['missing_keys'] and not status['mismatched_keys'] and not status['error_msgs']
    assert set(status['unexpected_keys'])<={'embeddings.position_ids'}
    tok=AutoTokenizer.from_pretrained(v_model,local_files_only=True,trust_remote_code=False)
    batch_enc=tok(sm,padding=False,truncation=False)
    length=np.array([len(x) for x in batch_enc['input_ids']])
    unk=sum(ids.count(tok.unk_token_id) for ids in batch_enc['input_ids'])
    v=[]
    model.eval()
    with torch.inference_mode():
        for i in range(0,len(sm),16):
            Q=tok(sm[i:i+16],padding=True,truncation=True,max_length=ceiling,return_tensors='pt')
            x=model(**Q).last_hidden_state
            mask=Q['attention_mask'].unsqueeze(-1).to(x.dtype)
            v.append(((x*mask).sum(1)/mask.sum(1).clamp_min(1)).cpu().numpy().astype(float))
    Z=np.concatenate(v)
    assert Z.shape==(len(g),600) and np.isfinite(Z).all()
    files={k:pe.sha(v_model/k) for k in ['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','spm.model','1_Pooling/config.json','sentence_bert_config.json']}
    upper=np.triu(np.ones((len(g),len(g)),dtype=bool),1);a=np.array(sm)
    collisions=(a[:,None]==a)&(g[:,None]!=g)&upper
    info={'snapshot':SNAPSHOT,'model_sha256':h,'tokenizer_configuration_sha256':files,
          'model_type':model.config.model_type,'layers':model.config.num_hidden_layers,
          'weights_loading_static_buffer_keys':status['unexpected_keys'],'transformers_version':transformers.__version__,
          'torch_version':str(torch.__version__),'canonicalizer_commit':actual,'n_items_encoded':len(Z),
          'canonicalizer_fallbacks':failures,'max_token_length_observed':int(length.max()),
          'length_limit':ceiling,'n_truncated':int((length>ceiling).sum()),'n_unknown_tokens':unk,
          'unique_model_inputs':len(set(sm)),'same_model_input_different_canonical_pairs':int(collisions.sum()),
          'same_model_input_different_chemical_cluster_pairs':int((collisions&(chem[:,None]!=chem)).sum())}
    return Z,info

def run(X,y,g,w,names,mods,prior,Z):
    original_batch=b.batch; align=[]
    def aug(X,y,t,v,w,names):
        B=original_batch(X,y,t,v,w,names)
        a=[]
        for name,F in [('old',X['polymer']),('new',Z)]:
            T,H,j=b.transform(F,t,v,mincov=.75)
            for k,f in [('linear','linear'),('RBF',1)]:
                B[name+'_'+k]=b.kernel(T,H,f)
            a.append(B[name+'_RBF'][0][np.triu_indices(len(t),1)])
        aug.last=spearmanr(*a).statistic
        return B
    methods=['locked','old_encoder_branch','polybert_branch','R3_plus_old','R3_plus_polybert']
    pred={k:[] for k in methods}; choice=[]; coeff=[]; gaps=[]
    try:
        b.batch=aug
        for seed in ct.FRESH:
            R={k:np.zeros(len(y)) for k in methods}
            for j,(t,v) in enumerate(b.split(g,5,seed)):
                s=seed+37*(j+1)
                C={}
                wf.PRESETS=OLD|ADD
                for a,c in b.split(g[t],3,s+1009):
                    q=wf.paths(X,y,g,w,names,t[a],t[c],mods,prior,s)
                    for k,M in q.items():C.setdefault(k,np.zeros((len(M),len(t))))[:,c]=M
                Q=wf.paths(X,y,g,w,names,t,v,mods,prior,s)
                align.append(aug.last)
                for short,lane,meta in [('old','old_encoder_branch','R3_plus_old'),('new','polybert_branch','R3_plus_polybert')]:
                    extra={k:x for k,x in ADD.items() if k.startswith(short+'_')}
                    E=np.stack([np.square(C[k]-y[t]).mean(1) for k in extra])
                    i,jj=np.unravel_index(E.argmin(),E.shape);k=list(extra)[i]
                    R[lane][v]=Q[k][jj]
                    choice.append((lane,k))
                    gaps.append((lane,float(np.sqrt(E[i,jj])),float(np.sqrt(np.mean(np.square(Q[k][jj]-y[v]))))))
                    wf.PRESETS=OLD|extra;keys=['ref',*wf.PRESETS]
                    W,S=wf.select({k:C[k] for k in keys},{k:Q[k] for k in keys},y[t],j)
                    R[meta][v]=W['blend_0.3'];coeff.append((meta,float(sum(S['blend_0.3'][k] for k in extra))))
                wf.PRESETS=OLD
                keys=['ref',*OLD]
                W,_=wf.select({k:C[k] for k in keys},{k:Q[k] for k in keys},y[t],j)
                R['locked'][v]=W['blend_0.3']
            for k in methods:pred[k].append(R[k])
            print(seed,{k:round(b.r2(y,v),4) for k,v in R.items()},flush=True)
    finally:
        b.batch=original_batch;wf.PRESETS=OLD
    from collections import Counter
    return {k:np.stack(v) for k,v in pred.items()},{'median_outer_train_RBF_rank_alignment':np.median(align),
            'by_branch_kernel_choices':{key:dict(Counter(k for l,k in choice if l==key)) for key in methods[1:3]},
            'mean_extra_branch_weight':{key:np.mean([w for l,w in coeff if l==key]) for key in methods[3:]},
            'inner_outer_mean_rmse':{key:np.mean([[x,y] for l,x,y in gaps if l==key],axis=0) for key in methods[1:3]}}

def main():
    a=argparse.ArgumentParser(description=__doc__)
    for k in ['source','model','canonicalizer','external','out']:
        a.add_argument('--'+k,required=True,type=Path)
    z=a.parse_args()
    assert pe.sha(z.external)==pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    X,y,g,ids,w,names,_=load(z.source)
    RDLogger.DisableLog('rdApp.*')
    old=json.loads((ROOT/'round3/weighted_fusion_results.json').read_text())
    with threadpool_limits(1):
        cg,_=neighborhood(g)
        Z,q=encode(g,cg,z.model,z.canonicalizer)
        q['old_encoder_features']=X['polymer'].shape[1]
        q['old_encoder_completely_missing_items']=int((~np.isfinite(X['polymer']).any(1)).sum())
        prior,_=tp.train_prior(ct.get_ext(z.external),g)
        mods=old_modules(z.source)
        out={'models':'Intact R3 with 8x/4x FTIR boosts. Matched old and new added branches use same FTIR/Chain and identical foldwise transforms, kernels and tuning. Neither learns embeddings from Bath Y.',
             'encoder_audit':q,'seed_order':ct.FRESH}
        print(q,flush=True)
        for label,G in [('canonical',g),('chemical',cg)]:
            p,diag=run(X,y,G,w,names,mods,prior,Z)
            rr=old[label]['plot_inputs']
            assert np.array_equal(rr['id'],ids) and np.allclose(rr['y'],y)
            assert np.allclose(p['locked'],rr['prediction_by_seed']['blend_0.3'],atol=1e-8,rtol=1e-8)
            M=compare(p,y,G)
            out[label]={'vs_locked':M,'diag':diag,'matched':{}}
            for a,c in [('old_encoder_branch','polybert_branch'),('R3_plus_old','R3_plus_polybert')]:
                out[label]['matched'][c]=compare({a:p[a],c:p[c]},y,G)[c]
            print(label,{k:v['mean_r2'] for k,v in M.items()},flush=True)
            dump(z.out,out)
if __name__=='__main__':
    main()
