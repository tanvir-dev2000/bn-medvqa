"""Matched Flower strategies with a single explicit proximal penalty."""
import copy
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.nn import functional as F
import numpy as np
import pandas as pd
from flwr.server.strategy import FedAvg,FedProx
from flwr.common import Code,ndarrays_to_parameters,parameters_to_ndarrays
from federation import Hospital,load,params,ROUNDS
from fusion import Head,seeds,folder,prepare
from client_data import partitions,mixed
from sklearn.metrics import f1_score

out=Path('runs/prox')
out.mkdir(parents=True,exist_ok=True)
class AllSites:
    def __init__(self):
        self.sites=[SimpleNamespace(cid=str(j)) for j in range(4)]
    def num_available(self):return len(self.sites)
    def sample(self,num_clients,min_num_clients):
        assert num_clients==4
        return self.sites

class ProxHospital(Hospital):
    def __init__(self,*args,weights=None):
        super().__init__(*args)
        self.weights=weights
    def fit(self,parameters,config):
        load(self.net,parameters)
        seed=config['rng']+self.site
        torch.manual_seed(seed)
        mu=config.get('proximal_mu',0.)
        reference=[p.detach().clone() for p in self.net.parameters()]
        opt=torch.optim.AdamW(self.net.parameters(),lr=.002,weight_decay=.01)
        self.net.train()
        for ids in torch.randperm(len(self.y),generator=torch.Generator().manual_seed(seed)).split(128):
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(self.net(self.q[ids],self.i[ids]),self.y[ids],weight=self.weights)
            if mu:
                loss=loss+mu/2*sum((p-r).square().sum() for p,r in zip(self.net.parameters(),reference))
            loss.backward()
            opt.step()
        with torch.no_grad():
            drift=sum((p-r).square().sum() for p,r in zip(self.net.parameters(),reference)).sqrt().item()
        return params(self.net),len(self.y),dict(drift=drift)

def context():
    tr,va,y,z,q,vq,img=prepare()
    kind=(folder/'selected.txt').read_text().strip()
    a,b=partitions(tr,va)
    train=mixed(tr,va,a)
    views={}
    for condition in ['raw','normalized']:
        x=vq['target'].clone()
        for style in ['standard','alternate']:
            mask=b.form.eq(style).values.copy()
            x[mask]=vq[('norm_' if condition=='normalized' else '')+style][mask]
        views[condition]=train[condition],x
    return tr,va,y,z,kind,img[kind],a,b,views

def run(ctx,condition,seed,mu,weights=None):
    tr,va,y,z,kind,(ti,vi),a,b,views=ctx
    tq,vq=views[condition]
    torch.manual_seed(seed)
    net=Head(ti.size(1),kind)
    manager=AllSites()
    sites=[np.flatnonzero(a.client.values==j) for j in range(4)]
    clients=[ProxHospital(net,tq[ix],ti[ix],y[ix],j,weights=weights).to_client() for j,ix in enumerate(sites)]
    config=dict(fraction_fit=1.,min_fit_clients=4,min_available_clients=4,accept_failures=False,
        on_fit_config_fn=lambda r:{'rng':seed*1000+10*r},
        fit_metrics_aggregation_fn=lambda rows:dict(drift=sum(n*d['drift'] for n,d in rows)/sum(n for n,_ in rows)))
    strategy=FedProx(proximal_mu=mu,**config) if mu else FedAvg(**config)
    strategy.inplace=False
    history=[]
    for r in range(1,ROUNDS+1):
        instructions=strategy.configure_fit(r,ndarrays_to_parameters(params(net)),manager)
        assert len(instructions)==4
        results=[]
        for site,ins in instructions:
            assert ins.config.get('proximal_mu',0)==mu
            fit=clients[int(site.cid)].fit(ins)
            assert fit.status.code==Code.OK and fit.num_examples==len(sites[int(site.cid)])
            results.append((site,fit))
        agg,metrics=strategy.aggregate_fit(r,results,[])
        load(net,parameters_to_ndarrays(agg))
        net.eval()
        with torch.no_grad():
            logits=net(vq,vi)
        history.append(dict(seed=seed,input=condition,mu=mu,round=r,accuracy=100*logits.argmax(1).eq(z).double().mean().item(),drift=metrics['drift']))
    stem=f'{condition}-{seed}-{mu:g}'+('-weighted' if weights is not None else '')
    torch.save({'head':net.state_dict(),'logits':logits,'kind':kind},out/(stem+'.pt'))
    print(stem,round(history[-1]['accuracy'],2),flush=True)
    return logits,history

def measure(ctx,logits):
    tr,va,y,z=ctx[:4]
    pred=logits.argmax(1).numpy()
    answers=np.array(sorted(set(tr.label)))[pred]
    ok=answers==va.label.to_numpy()
    f1=100*f1_score(va.label,answers,labels=sorted(va.label.unique()),average='macro',zero_division=0)
    return ok,f1

def paired(va,deltas):
    gr=pd.DataFrame(deltas).groupby(va.pixels)
    n,s=gr.size().values,gr.sum().values
    j=np.random.default_rng(711).integers(len(n),size=(5000,len(n)))
    ci=np.percentile(100*s[j].sum(axis=1)/n[j].sum(axis=1)[:,None],[2.5,97.5],axis=0)
    return pd.DataFrame(dict(delta_pp=100*s.sum(0)/n.sum(),low=ci[0],high=ci[1]),index=list(deltas))

def compare(ctx):
    rows=[];hist=[];sites=[];diff={}
    for cond in ['raw','normalized']:
        by={}
        for mu in [0,.01]:
            name='FedProx' if mu else 'FedAvg'
            hits=[]
            for seed in seeds:
                logits,h=run(ctx,cond,seed,mu)
                hist.extend(h)
                ok,f1=measure(ctx,logits)
                hits.append(ok)
                rows.append([cond,name,seed,100*ok.mean(),f1,np.mean([r['drift'] for r in h])])
                for j in range(4):
                    mask=ctx[7].client.eq(j)
                    sites.append([cond,name,seed,j+1,100*ok[mask].mean()])
            by[name]=np.mean(hits,axis=0)
        diff[cond]=by['FedProx']-by['FedAvg']
    scores=pd.DataFrame(rows,columns=['input','method','seed','accuracy','macro_f1','drift'])
    history=pd.DataFrame(hist)
    prev=pd.read_csv('reports/fl-rounds.csv').query("method=='FedAvg'")
    matched=history[history.mu==0].merge(prev,on=['input','seed','round'],validate='1:1')
    assert len(matched)==120 and np.allclose(matched.accuracy_x,matched.accuracy_y,atol=1e-5)
    ci=paired(ctx[1],diff)
    site=pd.DataFrame(sites,columns=['input','method','seed','client','accuracy'])
    for name,frame in [('seeds',scores),('rounds',history),('sites',site),('intervals',ci.rename_axis('input').reset_index())]:
        frame.to_csv('reports/prox-'+name+'.csv',index=False,float_format='%.6f')
    return scores,history,ci,site
