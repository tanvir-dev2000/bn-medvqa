"""Controlled frozen-encoder visual ablations. Labels come from training only."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import f1_score
from chest import extract,folder
from vqa_features import load_data,features
seeds=(711,712,713)
def prepare():
    tr,va=load_data()
    cache=features(tr,va)
    train,val=cache['train'],cache['val']
    ct,cv=extract(tr,va)
    vocab=sorted(set(tr.label))
    idx={v:i for i,v in enumerate(vocab)}
    y=torch.tensor([idx[s] for s in tr.label])
    z=torch.tensor([idx.get(s,-1) for s in va.label])
    assert (z<0).sum()==62 and len(idx)==620
    mu=train['target'].mean(0)
    q=F.normalize(train['target']-mu)
    vq={k:F.normalize(v-mu) for k,v in val.items() if k!='image'}
    img={}
    for key,a,b in [('ResNet',train['image'],val['image']),('DenseNet',ct[:,:1024],cv[:,:1024])]:
        m=a.mean(0)
        img[key]=(F.normalize(a-m),F.normalize(b-m))
    # Scale the auxiliary scores with training-only statistics.
    m=ct[:,1024:].mean(0)
    sd=ct[:,1024:].std(0).clamp_min(1e-6)
    img['Gated']=tuple(torch.cat([a,((b[:,1024:]-m)/sd).clamp(-4,4)/6],1)
                       for a,b in zip(img['DenseNet'],(ct,cv)))
    # Follow-up after the initial dense and gated arms underperformed.
    img['Blend']=tuple(torch.cat([r,d],1)*.30 for r,d in zip(img['ResNet'],img['DenseNet']))
    img['Bilinear']=img['ResNet']
    img['Question']=(q[:,:0],vq['target'][:,:0])
    torch.save(dict(vocab=vocab,question_center=mu,chest_center=ct[:,:1024].mean(0),score_center=m,score_sd=sd),folder/'metadata.pt')
    return tr,va,y,z,q,vq,img

class Head(nn.Module):
    def __init__(self,dim,kind):
        super().__init__()
        self.kind=kind
        if kind=='Bilinear':
            self.q=nn.Linear(768,256)
            self.v=nn.Linear(dim,256,bias=False)
            self.net=nn.Sequential(nn.Dropout(.3),nn.Linear(256,620))
        elif kind=='Gated':
            self.q=nn.Linear(768,192)
            self.v=nn.Linear(dim,192)
            self.net=nn.Sequential(nn.Dropout(.35),nn.Linear(384,620))
        else:
            self.net=nn.Sequential(nn.Linear(dim+768,256),nn.ReLU(),nn.Dropout(.4 if kind=='Blend' else .2),nn.Linear(256,620))
    def forward(self,q,i):
        if self.kind=='Bilinear':
            return self.net(self.q(q).relu()*(1+torch.tanh(self.v(i)*5)))
        if self.kind=='Gated':
            h=self.q(q)
            return self.net(torch.cat((h.relu(),self.v(i).tanh()*h.sigmoid()),1))
        return self.net(torch.cat((i,q),1))

def train_epoch(model,opt,q,i,y,ids,gen):
    model.train()
    for rows in ids[torch.randperm(len(ids),generator=gen)].split(128):
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(q[rows],i[rows]),y[rows])
        loss.backward()
        opt.step()
    model.eval()

def perms(va):
    rng=np.random.default_rng(711)
    for _ in range(30):
        order=np.arange(len(va))
        for rows in va.groupby('category').indices.values():
            order[rows]=rng.permutation(rows)
        yield order

def compare(bundle):
    tr,va,y,z,q,vq,img=bundle
    records,correct=[],{}
    for name,(a,b) in img.items():
        for seed in seeds:
            torch.manual_seed(seed)
            net=Head(a.size(1),name)
            opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
            gen=torch.Generator().manual_seed(seed)
            for _ in range(20):
                train_epoch(net,opt,q,a,y,torch.arange(len(y)),gen)
            torch.save(net.state_dict(),folder/f'{name}-{seed}.pt')
            with torch.no_grad():
                pred=net(vq['target'],b).argmax(1)
                ok=pred.eq(z).float()
                shuffled=torch.stack([net(vq['target'],b[p]).argmax(1).eq(z).float() for p in perms(va)]).mean(0)
            correct.setdefault(name,[]).append(ok.numpy())
            correct.setdefault(name+'_shuffle',[]).append(shuffled.numpy())
            records.append(dict(model=name,seed=seed,accuracy=100*ok.mean().item(),shuffled=100*shuffled.mean().item(),
                                gap=100*(ok-shuffled).mean().item()))
    scores=pd.DataFrame(records)
    scores.to_csv('reports/vision-seeds.csv',index=False,float_format='%.5f')
    c=pd.DataFrame({k:np.mean(v,axis=0) for k,v in correct.items()})
    cats=100*c[list(img)].groupby(va.category).mean()
    cats.to_csv('reports/vision-categories.csv',float_format='%.5f')
    summary=scores.groupby('model',sort=False)[['accuracy','shuffled','gap']].mean()
    # Choose on validation accuracy among all visual heads.
    chosen=summary.loc[['ResNet','DenseNet','Gated','Blend','Bilinear'],'accuracy'].idxmax()
    results=[]
    for model in ['ResNet','DenseNet','Gated','Blend','Bilinear']:
        for control in ['Question','ResNet',model+'_shuffle']:
            groups=(c[model]-c[control]).groupby(va.pixels)
            total,n=groups.sum().to_numpy(),groups.size().to_numpy()
            j=np.random.default_rng(711).integers(len(n),size=(5000,len(n)))
            dif=100*total[j].sum(1)/n[j].sum(1)
            results.append([model,control,100*total.sum()/n.sum(),*np.percentile(dif,[2.5,97.5])])
    ci=pd.DataFrame(results,columns=['model','control','delta','low','high'])
    ci.to_csv('reports/vision-intervals.csv',index=False,float_format='%.5f')
    (folder/'selected.txt').write_text(chosen)
    return summary,cats,ci,chosen
