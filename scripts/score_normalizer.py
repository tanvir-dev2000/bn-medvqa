"""Greedy, byte-level validation. All individual outputs stay under runs/."""
import torch, json, random, gc
from normalizer import clean, run, base, load_pairs, seed, AutoModelForSeq2SeqLM, AutoTokenizer
import pandas as pd

def distance(a,b):
    if a==b: return 0
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1):
            row.append(min(prev[j]+1,row[-1]+1,prev[j-1]+(x!=y)))
        prev=row
    return prev[-1]

@torch.inference_mode()
def predict(path,inputs):
    model=AutoModelForSeq2SeqLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16).cuda().eval()
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    output={}
    capped=set()
    keys=sorted(set(inputs),key=lambda s:(len(s.encode()),s))
    for i in range(0,len(keys),32):
        batch=keys[i:i+32]
        tokens=tok(batch,padding=True,return_tensors='pt').to('cuda')
        gen=model.generate(**tokens,max_new_tokens=256,num_beams=1,do_sample=False,use_cache=True)
        for src,ids in zip(batch,gen.tolist()):
            if 1 not in ids: capped.add(src)
            output[src]=clean(tok.decode(ids,skip_special_tokens=True))
        print(path,i+len(batch),'/',len(keys),flush=True)
    del model
    return output,capped

def scores(frame):
    rows=list(zip(frame.target,frame.pred))
    return dict(n=len(rows),cer=100*sum(distance(t,p) for t,p in rows)/sum(len(t) for t,p in rows),
                wer=100*sum(distance(t.split(),p.split()) for t,p in rows)/sum(len(t.split()) for t,p in rows),
                exact=100*sum(t==p for t,p in rows)/len(rows),capped=int(frame.capped.sum()))

def evaluate(df):
    assert distance('kitten','sitting')==3
    valid=df[df.split=='validation']
    med=valid.melt(id_vars=['file','index','target','category'],value_vars=['standard','alternate'],var_name='style',value_name='source')
    gen=random.Random(seed).sample([p for p in load_pairs('val') if len(p[0].encode())<=96 and len(p[1].encode())<=192],96)
    general=pd.DataFrame(gen,columns=['source','target']).assign(style='general')
    data=pd.concat([med,general],ignore_index=True)
    result=[]
    for name,path in [('raw',None),('general',run/'general'),('adapted',run/'adapted')]:
        if path:
            predictions,capped=predict(path,data.source)
            gc.collect()
            torch.cuda.empty_cache()
        else:
            predictions={s:s for s in data.source}
            capped=set()
        data['pred']=data.source.map(predictions)
        data['capped']=data.source.isin(capped)
        data.to_csv(run/f'predictions-{name}.csv',index=False)
        medical=data[data['style']!='general']
        strict=medical.assign(right=medical.target==medical.pred).groupby(['file','index']).right.all()
        for label,part in [('medical',medical),('unique_medical',medical.drop_duplicates(['target','style'])),*data.groupby('style')]:
            row={'stage':name,'set':label,**scores(part)}
            if label=='medical': row['both_correct_pct']=100*strict.mean()
            result.append(row)
        pd.DataFrame(result).to_csv(run/'progress.csv',index=False)
    return pd.DataFrame(result)
