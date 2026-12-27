"""Run with the project Python. Only aggregate counts leave the dataset."""
import csv, hashlib, io, json, sys, unicodedata
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image
root=Path(sys.argv[1] if len(sys.argv)>1 else '.')
file,=(root/'data/BanTMedQA').glob('*.parquet')
rows=pq.read_table(file).to_pylist()
def norm(s):
    return ' '.join(unicodedata.normalize('NFC',s or '').casefold().split())
def digest(im):
    return hashlib.sha256(str(im.size).encode()+im.convert('RGB').tobytes()).hexdigest()
images=[]
counts=Counter()
for r in rows:
    has=bool(r['image'] and r['image']['bytes'])
    assert has==(r['data_type']=='image-text')
    if has:
        with Image.open(io.BytesIO(r['image']['bytes'])) as im:
            images.append(digest(im))
    counts[r['data_type']+('_answered' if norm(r['answer']) else '_unanswered')]+=1
with (root/'data/processed/split.csv').open() as f:
    chest={r['pixels'] for r in csv.DictReader(f)}
q={k:{norm(r[k]) for r in rows if norm(r[k])} for k in ['question','question_bn','question_en']}
with (root/'data/processed/pairs_train.csv').open() as f:
    tlit=list(csv.DictReader(f))
print(json.dumps(dict(rows=len(rows),ids=len({r['id'] for r in rows}),groups=counts,complete_triples=sum(all(norm(r[k]) for k in q) for r in rows),unique_texts={k:len(v) for k,v in q.items()},decoded=len(images),unique_pixels=len(set(images)),chest_matches=len(chest.intersection(images)),train_text_matches={k:len(q[k].intersection(norm(r[c]) for r in tlit)) for k,c in [('question','banglish'),('question_bn','bangla')]},types=Counter(r['question_type'] for r in rows),categories=Counter(r['medical_category'] for r in rows)),indent=2))
