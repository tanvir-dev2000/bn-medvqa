"""Generate synthetic spellings without reading answers or copying images."""
from pathlib import Path
from collections import Counter
import csv, re, json
import pandas as pd
import pyarrow.parquet as pq
from normalizer import clean

def prepare():
    root=Path('data/processed')
    with open('scripts/lexicon.tsv') as f:
        lex={clean(r['bangla']):(r['standard'],r['alternate']) for r in csv.DictReader(f,delimiter='\t')}
    def convert(s,i):
        return re.sub('[ঀ-৿]+',lambda m:lex[m[0]][i],s)
    idx=pd.read_csv(root/'split.csv',dtype={'image_id':str})
    files=[]
    for f in sorted(Path('data/raw/BanglaMedVQA').glob('chest*.parquet')):
        rows=pq.read_table(f,columns=['question_bn','category','image_id']).to_pandas()
        files.append(rows.assign(file=f.name,index=rows.index))
    df=idx.merge(pd.concat(files),on=['file','index','image_id'],validate='1:1')
    assert len(df)==len(idx) and df.groupby('pixels').split.nunique().max()==1
    df['target']=df.question_bn.map(clean)
    cols=['standard','alternate']
    for i,c in enumerate(cols):
        df[c]=df.target.map(lambda s:convert(s,i))
        assert df[c].str.fullmatch('[a-z ,?/-]+').all()
        for s,t in zip(df.target,df[c]):
            assert re.findall('[?,/]',s)==re.findall('[?,/]',t)
            assert len(s.split())==len(t.split())
    if (df.standard==df.alternate).any():
        raise ValueError('Need more distinct spellings')
    df.to_csv(root/'medical_variants.csv',index=False)
    long=df.melt(id_vars=['split','pixels','target','category','file','index'],value_vars=cols,var_name='style',value_name='source')
    held=long[long.split!='train']
    train=long[long.split=='train'].drop_duplicates(['source','target'])
    ambiguous=long.groupby('source').target.nunique().gt(1)
    safe=train[~train.target.isin(held.target)&~train.source.isin(held.source)&~train.source.isin(ambiguous[ambiguous].index)]
    assert not set(safe.target)&set(held.target) and not set(safe.source)&set(held.source)
    safe[['source','target']].to_csv(root/'medical_tune.csv',index=False)
    summary={'questions':len(df),'variants':len(long),'vocabulary':len(lex),'ambiguous_inputs':int(ambiguous.sum()),'candidate_pairs':len(train),'adaptation_pairs':len(safe),'adaptation_targets':safe.target.nunique(),'splits':df.split.value_counts().to_dict()}
    Path('reports/variants.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
    return df,safe
if __name__=='__main__':
    prepare()
