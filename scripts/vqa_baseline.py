"""Fixed-budget pooled classification experiments. Only validation is scored."""
import difflib, json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score
from vqa_features import out,keys,styles

def review():
    rows=pd.read_csv('runs/byt5-pilot/validation_review.csv',keep_default_na=False)
    assert len(rows)==132
    def classify(t,p):
        if (t,p) in [('কোনো','কোনও'),('শনাক্ত','সনাক্ত'),('শনাক্তকৃত','সনাক্তকৃত'),('ধরনের','ধরণের')]:
            return 'Spelling variant'
        if set(t.replace('?','').split()+p.replace('?','').split()) <= {'কি','কী'}:
            return 'Question particle'
        if t.startswith(('কারডিও','এফিউ','অ্যাট','নডি','নোড','নডু','নিউ','ইনফি','এক্স','প্রজেক','অ্যানাট','শারীরিক')):
            return 'Medical or imaging term'
        return 'Other wording'
    edits=[]
    for i,r in rows.iterrows():
        a,b=r.target.split(),r.pred.split()
        for code,l,h,j,k in difflib.SequenceMatcher(None,a,b).get_opcodes():
            if code=='equal': continue
            t,p=' '.join(a[l:h]),' '.join(b[j:k])
            edits.append((i,t,p,classify(t,p)))
    changes=pd.DataFrame(edits,columns=['row','expected','produced','type'])
    priority=['Medical or imaging term','Other wording','Question particle','Spelling variant']
    rows['review_type']=changes.groupby('row').type.apply(lambda g:min(g,key=priority.index))
    assert rows.review_type.notna().all()
    rows['review_status']='triaged; awaiting independent review'
    rows.to_csv(out/'reviewed.csv',index=False)
    changes.value_counts(['expected','produced','type']).rename('count').to_csv(out/'changes.csv')
    tab=pd.crosstab(rows.review_type,rows.category,margins=True)
    tab.to_csv('reports/error-triage.csv')
    print(len(changes),'edits,',len(changes.drop_duplicates(['expected','produced'])),'distinct substitutions')
    return tab

seeds=[711,712,713]
modes=['image','question','combined']
epochs=20

def fit(tr,va,cache):
    labels=sorted(set(tr.label))
    mapping={v:i for i,v in enumerate(labels)}
    y=torch.tensor(tr.label.map(mapping).tolist())
    truth=va.label.to_numpy()
    assert len(labels)==620 and (~va.label.isin(labels)).sum()==62
    train,valid=cache['train'],cache['val']
    mu={k:train[k].mean(0) for k in ('image','target')}
    def center(x,k):
        return F.normalize(x-mu[k],dim=1)
    xi=center(train['image'],'image')
    xq=center(train['target'],'target')
    vi=center(valid['image'],'image')
    vq={k:center(v,'target') for k,v in valid.items() if k!='image'}
    def join(i,q,mode):
        if mode=='image':return i
        if mode=='question':return q
        return torch.cat([i,q],1)
    records,history=[],[]
    for mode in modes:
        x=join(xi,xq,mode)
        for seed in seeds:
            torch.manual_seed(seed)
            gen=torch.Generator().manual_seed(seed)
            model=nn.Sequential(nn.Linear(x.size(1),256),nn.ReLU(),nn.Dropout(.2),nn.Linear(256,len(labels)))
            opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
            for epoch in range(1,epochs+1):
                model.train()
                loss_sum=0
                for ix in torch.randperm(len(x),generator=gen).split(128):
                    opt.zero_grad(set_to_none=True)
                    loss=F.cross_entropy(model(x[ix]),y[ix])
                    loss.backward()
                    opt.step()
                    loss_sum+=loss.item()*len(ix)
                model.eval()
                with torch.no_grad():
                    scores=model(join(vi,vq['target'],mode))
                    accuracy=(np.array(labels)[scores.argmax(1).numpy()]==truth).mean()
                history.append((mode,seed,epoch,loss_sum/len(x),100*accuracy))
            torch.save({'head':model.state_dict(),'centers':mu,'labels':labels,'mode':mode,'seed':seed},out/f'{mode}-{seed}.pt')
            with torch.no_grad():
                for k,q in vq.items():
                    idx=model(join(vi,q,mode)).argmax(1).numpy()
                    records.append(pd.DataFrame(dict(mode=mode,seed=seed,form=k,row=np.arange(len(va)),pred=np.array(labels)[idx],truth=truth,category=va.category)))
                if mode=='combined':
                    for rep in range(20):
                        perm=torch.randperm(len(va),generator=gen)
                        idx=model(join(vi[perm],vq['target'],mode)).argmax(1).numpy()
                        records.append(pd.DataFrame(dict(mode='shuffled',seed=seed,form='target',row=np.arange(len(va)),pred=np.array(labels)[idx],truth=truth,category=va.category,rep=rep)))
            print(mode,seed,round(100*accuracy,2),flush=True)
    df=pd.concat(records,ignore_index=True)
    df['correct']=df.pred==df.truth
    df.to_csv(out/'predictions.csv',index=False)
    hist=pd.DataFrame(history,columns=['mode','seed','epoch','loss','accuracy'])
    hist.to_csv('reports/vqa-learning.csv',index=False,float_format='%.5f')
    return df,hist

def summarize(df,va):
    d=df[df['mode']!='shuffled']
    classes=sorted(va.label.unique())
    sets={'Bangla':['target'],'Banglish':styles,'Normalized':['norm_'+s for s in styles]}
    records=[]
    for (mode,seed),part in d.groupby(['mode','seed']):
        for name,forms in sets.items():
            rows=part[part.form.isin(forms)]
            assert len(rows)==333*len(forms)
            pair=rows.groupby('row')
            records.append(dict(model=mode,seed=seed,input=name,accuracy=100*rows.correct.mean(),
                macro_f1=100*f1_score(rows.truth,rows.pred,labels=classes,average='macro',zero_division=0),
                both_correct=100*pair.correct.all().mean() if len(forms)==2 else np.nan,
                agreement=100*pair.pred.nunique().eq(1).mean() if len(forms)==2 else np.nan))
    scores=pd.DataFrame(records)
    scores.to_csv('reports/vqa-seeds.csv',index=False,float_format='%.5f')
    summary=scores.groupby(['model','input']).agg(accuracy=('accuracy','mean'),sd=('accuracy','std'),macro_f1=('macro_f1','mean'),both_correct=('both_correct','mean'),agreement=('agreement','mean'))
    summary.to_csv('reports/vqa-summary.csv',float_format='%.5f')
    cats=100*d[d.form=='target'].groupby(['category','mode']).correct.mean().unstack()
    cats.to_csv('reports/vqa-categories.csv',float_format='%.5f')
    # Paired bootstrap over validation X-rays, retaining all questions for each image.
    by_row=df[df.form=='target'].groupby(['row','mode']).correct.mean().unstack()
    paired=d[d['mode']=='combined'].groupby(['row','form']).correct.mean().unstack()
    diffs=pd.DataFrame({'combined_minus_question':by_row.combined-by_row.question,
                        'combined_minus_shuffled':by_row.combined-by_row.shuffled,
                        'normalized_minus_raw':paired[['norm_standard','norm_alternate']].mean(axis=1)-paired[styles].mean(axis=1)})
    groups=diffs.groupby(va.pixels)
    sums,counts=groups.sum().values,groups.size().values
    picks=np.random.default_rng(711).integers(len(counts),size=(5000,len(counts)))
    draws=100*sums[picks].sum(axis=1)/counts[picks].sum(axis=1)[:,None]
    ci=pd.DataFrame({'delta_pp':100*diffs.mean(),'low':np.percentile(draws,2.5,axis=0),'high':np.percentile(draws,97.5,axis=0)})
    ci.to_csv('reports/vqa-intervals.csv',float_format='%.5f')
    print('Validation answer strings:',len(classes),'Shuffled accuracy:',round(100*by_row.shuffled.mean(),2))
    return summary,cats,ci
