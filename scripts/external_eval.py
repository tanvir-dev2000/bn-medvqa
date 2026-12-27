"""Aggregate-only evaluation of two frozen checkpoints on gated text."""
import gc,re,unicodedata
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from normalizer import run,clean
from score_normalizer import predict,distance

def chunks(text,limit=90):
    result=[]
    for word in text.split():
        if result and len((result[-1]+' '+word).encode())<=limit:
            result[-1]+=' '+word
        else:
            result.append(word)
    assert ' '.join(result)==text
    return result

def numbers(text):
    return [''.join(str(unicodedata.decimal(c)) for c in s) for s in re.findall(r'\d+',text)]

def evaluate():
    path,=Path('data/BanTMedQA').glob('*.parquet')
    frame=pd.read_parquet(path,columns=['question','question_bn'])
    source=frame.question.map(clean).tolist()
    target=frame.question_bn.map(clean).tolist()
    assert len(source)==196 and all(source) and all(target)
    groups=[chunks(x) for x in source]
    pieces=[x for g in groups for x in g]
    print(len(source),'questions;',len(pieces),'chunks;',sum(len(g)>1 for g in groups),'multi-chunk questions')
    print('Max chunk size in bytes:',max(len(x.encode()) for x in pieces))
    rows=[]
    for stage in ('general','adapted'):
        outputs,capped=predict(run/stage,pieces)
        for idx,(g,x,t) in enumerate(zip(groups,source,target)):
            p=clean(' '.join(outputs[s] for s in g))
            rows.append(dict(stage=stage,idx=idx,group='one' if len(g)==1 else 'multiple',
                ce=distance(t,p),chars=len(t),we=distance(t.split(),p.split()),words=len(t.split()),
                exact=t==p,has_digit=bool(numbers(x)),preserved=numbers(x)==numbers(p),
                capped=any(s in capped for s in g),empty=not p))
        del outputs
        gc.collect()
        torch.cuda.empty_cache()
    results=pd.DataFrame(rows)
    summary=[]
    for stage,d in results.groupby('stage',sort=False):
        for label,part in [('all',d),*d.groupby('group')]:
            digits=part[part.has_digit]
            summary.append(dict(model=stage,group=label,n=len(part),cer=100*part.ce.sum()/part.chars.sum(),
                       wer=100*part.we.sum()/part.words.sum(),exact_n=int(part.exact.sum()),
                       digit_n=len(digits),digits_preserved=int(digits.preserved.sum()),
                       digit_pct=100*digits.preserved.mean(),capped_n=int(part.capped.sum()),empty=int(part['empty'].sum())))
    table=pd.DataFrame(summary)
    table.to_csv('reports/external-normalization.csv',index=False,float_format='%.5f')
    pair=results.pivot(index='idx',columns='stage',values='ce')
    delta=(pair.adapted-pair.general).to_numpy()
    sizes=np.array(list(map(len,target)))
    draws=np.random.default_rng(711).integers(len(source),size=(5000,len(source)))
    lo,hi=np.percentile(100*delta[draws].sum(1)/sizes[draws].sum(1),[2.5,97.5])
    print('Adapted minus general CER, percentage points and 95% paired bootstrap interval:',round(100*delta.sum()/sizes.sum(),2),round(lo,2),round(hi,2))
    print('Questions with fewer / equal / more character errors:',(delta<0).sum(),(delta==0).sum(),(delta>0).sum())
    return table
