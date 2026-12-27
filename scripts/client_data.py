"""One language assignment per row, held fixed across all training regimes."""
import gc,hashlib
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer,AutoModel
from vqa_features import load_data,features
from normalizer import run
from score_normalizer import predict
from pathlib import Path
out=Path('runs/flower')
out.mkdir(exist_ok=True,parents=True)
rates=[.10,.35,.65,.90]

def assign(df,seed):
    rng=np.random.default_rng(seed)
    d=df[['pixels','image_id','file','index','category']].copy()
    for i,keys in enumerate(np.array_split(rng.permutation(df.pixels.unique()),4)):
        rows=rng.permutation(df.index[df.pixels.isin(keys)])
        d.loc[rows,'client']=i
        d.loc[rows,'form']='target'
        chosen=rows[:round(rates[i]*len(rows))]
        d.loc[chosen,'form']=rng.choice(['standard','alternate'],len(chosen))
    d['client']=d.client.astype(int)
    assert d.groupby('pixels').client.nunique().max()==d.groupby('image_id').client.nunique().max()==1
    return d

def partitions(tr,va):
    a,b=assign(tr,711),assign(va,712)
    assert not set(a.pixels)&set(b.pixels) and not set(a.image_id)&set(b.image_id)
    meta=[]
    for part,df in [('train',a),('validation',b)]:
        df.to_csv(out/f'{part}-assignment.csv',index=False)
        for i,g in df.groupby('client'):
            meta.append([part,i+1,len(g),g.pixels.nunique(),(g.form!='target').sum(),100*(g.form!='target').mean()])
    pd.DataFrame(meta,columns=['split','client','questions','images','banglish','banglish_pct']).to_csv('reports/clients.csv',index=False,float_format='%.3f')
    return a,b

@torch.inference_mode()
def mixed(tr,va,a):
    path=out/'text.pt'
    sig=hashlib.sha256((tr.to_csv(index=False)+a.to_csv(index=False)+str((run/'adapted/model.safetensors').stat().st_mtime_ns)).encode()).hexdigest()
    if path.exists():
        data=torch.load(path,weights_only=True)
        if data['signature']==sig:return data
    cache=features(tr,va)['train']['target']
    ids=a.index[a.form!='target'].tolist()
    raw=[tr.loc[i,a.loc[i,'form']] for i in ids]
    predictions,capped=predict(run/'adapted',raw)
    torch.cuda.empty_cache()
    texts=sorted(set(raw)|set(predictions.values()),key=lambda x:(len(x),x))
    model=AutoModel.from_pretrained('models/xlm-roberta-base',local_files_only=True,add_pooling_layer=False).cuda().eval()
    tokenizer=AutoTokenizer.from_pretrained('models/xlm-roberta-base',local_files_only=True)
    vec={}
    for j in range(0,len(texts),48):
        batch=texts[j:j+48]
        x=tokenizer(batch,padding=True,return_tensors='pt').to('cuda')
        h=model(**x).last_hidden_state
        mask=x.attention_mask.unsqueeze(-1)
        vec.update(zip(batch,((h*mask).sum(1)/mask.sum(1)).cpu()))
    data={'signature':sig,'capped':len(capped)}
    for name,strings in [('raw',raw),('normalized',[predictions[x] for x in raw])]:
        z=cache.clone()
        z[ids]=torch.stack([vec[x] for x in strings])
        data[name]=F.normalize(z-cache.mean(0))
    torch.save(data,path)
    return data
if __name__=='__main__':
    tr,va=load_data()
    a,b=partitions(tr,va)
    print('Capped',mixed(tr,va,a)['capped'])
