import csv, json, unicodedata
from pathlib import Path
from collections import Counter

out=Path('data/processed')
out.mkdir(parents=True,exist_ok=True)
def norm(text):
    return ' '.join(unicodedata.normalize('NFC',text).split())
held=set()
report={}
for split in ['test','val','train']:
    file,=Path('data/raw/BanglaTLit/data').glob('*_'+split+'.csv')
    seen=set()
    stats=Counter()
    with file.open(encoding='utf-8-sig',newline='') as src, (out/f'pairs_{split}.csv').open('w',newline='') as dst:
        writer=csv.writer(dst)
        writer.writerow(['id','banglish','bangla'])
        for row in csv.DictReader(src):
            stats['total']+=1
            x,y=map(norm,(row['text_transliterated'],row['text_bengali']))
            key=x.casefold()
            if not x or not y: stats['missing']+=1
            elif key in held: stats['held_out_input']+=1
            elif (key,y) in seen: stats['duplicate']+=1
            else:
                seen.add((key,y))
                writer.writerow([row['id'],x,y])
                stats['kept']+=1
    held.update(k for k,y in seen)
    report[split]=stats
Path('reports').mkdir(exist_ok=True)
Path('reports/pairs.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
