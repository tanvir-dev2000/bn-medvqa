"""Measure answer coverage without opening the test labels."""
from collections import Counter, defaultdict
import csv, json
from pathlib import Path
import pyarrow.parquet as pq

groups=defaultdict(list)
with open('data/processed/split.csv') as f:
    for r in csv.DictReader(f):
        if r['split'] in {'train','validation'}:
            groups[r['file']].append(r)
counts={'train':Counter(),'validation':Counter()}
for file,items in groups.items():
    answers=pq.read_table(Path('data/raw/BanglaMedVQA')/file,columns=['answer_bn'])['answer_bn'].to_pylist()
    for r in items:
        counts[r['split']][answers[int(r['index'])].strip()]+=1
train,val=counts.values()
report={'train_labels':len(train),'train_singletons':sum(n==1 for n in train.values()),
        'validation_rows':val.total(),'validation_unseen_rows':sum(val[k] for k in val.keys()-train.keys()),
        'validation_coverage_by_vocabulary_size':{}}
for k in [10,50,100,250,len(train)]:
    labels=dict(train.most_common(k))
    report['validation_coverage_by_vocabulary_size'][k]=round(sum(val[x] for x in labels)/val.total(),4)
Path('reports/answers.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
