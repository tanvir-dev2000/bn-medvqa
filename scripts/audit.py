"""Read all chest X-rays, check split overlap and build a grouped research split."""
import hashlib, io, json, csv, random
from collections import Counter
from pathlib import Path
from PIL import Image
import pyarrow.parquet as pq

root=Path("data/raw/BanglaMedVQA")
rows=[]
parent={}
def group(key):
    parent.setdefault(key,key)
    while parent[key]!=key:
        parent[key]=parent[parent[key]]
        key=parent[key]
    return key

for file in sorted(root.glob("chest_xray_*.parquet")):
    split=file.name.split('_')[2].split('-')[0]
    index=0
    for batch in pq.ParquetFile(file).iter_batches(batch_size=8):
        for item in batch.to_pylist():
            with Image.open(io.BytesIO(item['image']['bytes'])) as im:
                pixels=im.convert("RGB")
                digest=hashlib.sha256(str(im.size).encode()+pixels.tobytes()).hexdigest()
            iid=item['image_id']
            assert iid and item['question_bn'].strip() and item['answer_bn'].strip(),(file,index)
            parent[group('id:'+iid)]=group(digest)
            rows.append(dict(file=file.name,index=index,official=split,image_id=iid,pixels=digest))
            index+=1
counts=Counter(r['official'] for r in rows)
assert counts=={'train':3500,'test':200},counts
def shared(field):
    return len(set.intersection(*[{r[field] for r in rows if r['official']==s} for s in counts]))
test={group(r['pixels']) for r in rows if r['official']=='test'}
train=sorted({group(r['pixels']) for r in rows}-test)
assert len(train)>=5
random.Random(711).shuffle(train)
val=set(train[:max(1,round(.1*len(train)))])
for r in rows:
    g=group(r['pixels'])
    r['split']='test' if r['official']=='test' else 'excluded' if g in test else 'validation' if g in val else 'train'
out=Path('data/processed')
out.mkdir(exist_ok=True,parents=True)
with (out/'split.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
report=dict(official=counts,unique_pixels=len({r['pixels'] for r in rows}),shared_ids=shared('image_id'),shared_pixels=shared('pixels'),prepared=Counter(r['split'] for r in rows))
Path('reports').mkdir(exist_ok=True)
Path('reports/audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
