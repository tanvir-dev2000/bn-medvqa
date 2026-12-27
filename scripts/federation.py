"""Synchronous in-process Flower simulation on fixed feature partitions."""
from types import SimpleNamespace
import copy
import numpy as np
import pandas as pd
import torch
from flwr.client import NumPyClient
from flwr.server.strategy import FedAvg
from flwr.common import FitIns, Code, Status, FitRes, ndarrays_to_parameters,parameters_to_ndarrays
from sklearn.metrics import f1_score
from client_data import partitions,mixed,out
from fusion import Head,folder,seeds,train_epoch
ROUNDS=20

def params(net):
    return [a.detach().cpu().numpy().copy() for a in net.parameters()]

@torch.no_grad()
def load(net,arrays):
    for p,a in zip(net.parameters(),arrays,strict=True):
        p.copy_(torch.from_numpy(a))

def step(net,q,i,y,seed):
    torch.manual_seed(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    train_epoch(net,opt,q,i,y,torch.arange(len(y)),torch.Generator().manual_seed(seed))

class Hospital(NumPyClient):
    def __init__(self,prototype,q,i,y,site):
        self.net=copy.deepcopy(prototype)
        self.q,self.i,self.y,self.site=q,i,y,site
    def fit(self,parameters,config):
        load(self.net,parameters)
        step(self.net,self.q,self.i,self.y,config['rng']+self.site)
        return params(self.net),len(self.y),{}

def experiment(bundle):
    tr,va,y,z,q,vq,img=bundle
    kind=(folder/'selected.txt').read_text().strip()
    a,b=partitions(tr,va)
    data=mixed(tr,va,a)
    print('Head:',kind,'Capped train inputs:',data['capped'])
    ti,vi=img[kind]
    sites=[np.flatnonzero(a.client.values==j) for j in range(4)]
    held=[np.flatnonzero(b.client.values==j) for j in range(4)]
    assert sorted(np.concatenate(sites))==list(range(len(y)))
    strategy=FedAvg(fraction_fit=1.0,min_fit_clients=4,min_available_clients=4,accept_failures=False,inplace=False)
    hist=[]; scores=[]; site_stats=[]; row_results=[]
    for condition in ['raw','normalized']:
        tq=data[condition]
        x=vq['target'].clone()
        for style in ['standard','alternate']:
            mask=b.form.eq(style).values
            x[mask]=vq[('norm_' if condition=='normalized' else '')+style][mask]
        for seed in seeds:
            torch.manual_seed(seed)
            global_net=Head(ti.size(1),kind)
            pool=copy.deepcopy(global_net)
            locals_=[copy.deepcopy(pool) for _ in sites]
            clients=[Hospital(pool,tq[ix],ti[ix],y[ix],j).to_client() for j,ix in enumerate(sites)]
            for r in range(1,ROUNDS+1):
                rng=seed*1000+10*r
                step(pool,tq,ti,y,rng+4)
                ins=FitIns(ndarrays_to_parameters(params(global_net)),{'rng':rng})
                updates=[]
                for j,ix in enumerate(sites):
                    step(locals_[j],tq[ix],ti[ix],y[ix],rng+j)
                    fit=clients[j].fit(ins)
                    assert fit.status.code==Code.OK and fit.num_examples==len(ix)
                    updates.append((SimpleNamespace(cid=str(j)),fit))
                aggregate,_=strategy.aggregate_fit(r,updates,[])
                arrays=parameters_to_ndarrays(aggregate)
                if r in (1,ROUNDS):
                    # Independently confirm sample weighting of every layer.
                    manual=zip(*(parameters_to_ndarrays(f.parameters) for _,f in updates))
                    for a1,parts in zip(arrays,manual,strict=True):
                        ref=sum(p*len(ids) for p,ids in zip(parts,sites))/len(y)
                        np.testing.assert_allclose(a1,ref,atol=1e-6,rtol=1e-5)
                load(global_net,arrays)
                global_net.eval()
                with torch.no_grad():
                    local=torch.empty_like(z)
                    for j,ix in enumerate(held):
                        local[ix]=locals_[j](x[ix],vi[ix]).argmax(1)
                    preds={'Local':local,'Pooled':pool(x,vi).argmax(1),'FedAvg':global_net(x,vi).argmax(1)}
                    for method,p in preds.items():
                        ok=(p==z).numpy()
                        acc=ok.mean()*100
                        hist.append([condition,seed,r,method,acc])
                        if r!=ROUNDS:continue
                        # Distinguish all unseen answer strings when scoring macro F1.
                        labels=sorted(tr.label.unique())
                        strings=np.array(labels)[p.numpy()]
                        f1=100*f1_score(va.label,strings,labels=sorted(va.label.unique()),average='macro',zero_division=0)
                        scores.append([condition,seed,method,acc,f1])
                        for j,ix in enumerate(held):
                            site_stats.append([condition,seed,method,j+1,len(ix),100*ok[ix].mean()])
                        row_results.append(pd.DataFrame(dict(input=condition,seed=seed,method=method,row=np.arange(len(ok)),correct=ok)))
                if r%5==0:
                    pd.DataFrame(hist,columns=['input','seed','round','method','accuracy']).to_csv(out/'progress.csv',index=False)
            print(condition,seed,'done',flush=True)
            torch.save({'FedAvg':global_net.state_dict(),'Pooled':pool.state_dict(),'Local':[m.state_dict() for m in locals_],
                        'kind':kind,'seed':seed},out/f'{condition}-{seed}.pt')
    h=pd.DataFrame(hist,columns=['input','seed','round','method','accuracy'])
    s=pd.DataFrame(scores,columns=['input','seed','method','accuracy','macro_f1'])
    site=pd.DataFrame(site_stats,columns=['input','seed','method','client','n','accuracy'])
    rows=pd.concat(row_results)
    rows.to_csv(out/'correctness.csv',index=False)
    paired=rows.groupby(['row','input','method']).correct.mean().unstack(['input','method'])
    deltas={'FedAvg normalization':paired['normalized','FedAvg']-paired['raw','FedAvg']}
    for alt in ['Local','Pooled']:
        deltas['Normalized FedAvg minus '+alt]=paired['normalized','FedAvg']-paired['normalized',alt]
    gr=pd.DataFrame(deltas).groupby(va.pixels)
    sizes,sums=gr.size().values,gr.sum().values
    picks=np.random.default_rng(711).integers(len(sizes),size=(5000,len(sizes)))
    ci=np.percentile(100*sums[picks].sum(axis=1)/sizes[picks].sum(axis=1)[:,None],[2.5,97.5],axis=0)
    intervals=pd.DataFrame(dict(delta=100*sums.sum(0)/sizes.sum(),low=ci[0],high=ci[1]),index=list(deltas))
    intervals.to_csv('reports/fl-intervals.csv',float_format='%.5f')
    for name,df in [('rounds',h),('scores',s),('clients',site)]:
        df.to_csv(f'reports/fl-{name}.csv',index=False,float_format='%.5f')
    return h,s,site,intervals
