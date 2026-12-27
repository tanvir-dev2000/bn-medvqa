"""Rare label experiments based on training frequencies only."""
import numpy as np
import torch
from torch.nn import functional as F
import pandas as pd
from proximal import seeds,run,out,measure,paired

def retrieval(ctx):
    tr,va,y,z,kind,(ti,vi),a,b,views=ctx
    tq,vq=views['normalized']
    # Centroids from class sums. In this simulation the coordinator sees
    # training labels and feature sums, including singletons.
    embeddings=torch.cat([tq,ti*.5],dim=1)
    test=torch.cat([vq,vi*.5],dim=1)
    total=torch.zeros(620,embeddings.shape[1])
    for site in range(4):
        ix=np.flatnonzero(a.client.values==site)
        total+=torch.zeros_like(total).index_add_(0,y[ix],embeddings[ix])
    return F.normalize(test)@F.normalize(total).T

def experiment(ctx):
    tr,va,y,z=ctx[:4]
    counts=y.bincount()
    sizes=va.label.map(tr.label.value_counts()).fillna(0).astype(int)
    bins=pd.cut(sizes,[-1,0,10,99,np.inf],labels=['Unseen','Rare','Medium','Frequent'])
    weights=counts.float().rsqrt()
    print('Validation rows by training frequency:')
    print(bins.value_counts(sort=False))
    near=retrieval(ctx)
    rare=counts<=10
    rank=near.masked_fill(~rare,-torch.inf).argsort(dim=1,descending=True)
    rows=[]; per=[]; vectors={}
    for mu,method in [(0,'FedAvg'),(.01,'FedProx')]:
        for seed in seeds:
            base=torch.load(out/f'normalized-{seed}-{mu:g}.pt',map_location='cpu',weights_only=True)['logits']
            weighted,_=run(ctx,'normalized',seed,mu,weights)
            for policy,logits in [('Standard',base),('Weighted',weighted),('Rare shortlist',base)]:
                top=logits.topk(5,dim=1).indices
                if policy=='Rare shortlist':
                    # Reserve two slots for rare prototypes without changing the top three.
                    top=torch.tensor([left[:3]+[x for x in candidates if x not in left[:3]][:2]
                                      for left,candidates in zip(top.tolist(),rank.tolist())])
                    assert all(len(set(t))==5 for t in top.tolist())
                ok,f1=measure(ctx,logits)
                hit=(top==z[:,None]).any(1).numpy()
                assert np.all(ok<=hit) and not hit[sizes==0].any()
                for k,values in [('top1',ok),('top5',hit)]:
                    vectors.setdefault((method,policy,k),[]).append(values)
                rows.append([method,policy,seed,100*ok.mean(),f1,100*hit.mean(),100*ok[bins=='Rare'].mean(),100*hit[bins=='Rare'].mean()])
                for name in bins.cat.categories:
                    m=bins==name
                    per.append([method,policy,seed,name,m.sum(),100*ok[m].mean(),100*hit[m].mean()])
    df=pd.DataFrame(rows,columns=['method','policy','seed','accuracy','macro_f1','top5','rare_top1','rare_top5'])
    by=pd.DataFrame(per,columns=['method','policy','seed','frequency','n','top1','top5'])
    deltas={}
    for method in ['FedAvg','FedProx']:
        for policy,key in [('Weighted','top1'),('Rare shortlist','top5')]:
            deltas[method+' '+policy+' '+key]=np.mean(vectors[method,policy,key],0)-np.mean(vectors[method,'Standard',key],0)
    ci=paired(va,deltas)
    mask=(bins=='Rare').values
    rare_ci=paired(va[mask].reset_index(drop=True),{k:v[mask] for k,v in deltas.items()})
    pd.concat([ci.assign(group='all'),rare_ci.assign(group='rare')]).rename_axis('contrast').to_csv('reports/rare-intervals.csv',float_format='%.5f')
    df.to_csv('reports/rare-scores.csv',index=False,float_format='%.5f')
    by.to_csv('reports/rare-bins.csv',index=False,float_format='%.5f')
    return df,by,ci,rare_ci
