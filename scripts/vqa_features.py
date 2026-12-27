"""Build frozen features only for training and validation. Run from repo root."""
from pathlib import Path
import io, hashlib, gc
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
import torch, torchvision
from transformers import AutoTokenizer, AutoModel

out=Path('runs/vqa')
out.mkdir(exist_ok=True,parents=True)
keys=['file','index']
styles=['standard','alternate']
def load_data():
    d=pd.read_csv('data/processed/medical_variants.csv',keep_default_na=False)
    d=d[d.split.isin(['train','validation'])].copy()
    assert len(d)==3500 and d.file.str.startswith('chest_xray_train').all()
    answers=[]
    for file in sorted(d.file.unique()):
        a=pq.read_table(Path('data/raw/BanglaMedVQA')/file,columns=['answer_bn','image_id']).to_pandas()
        answers.append(a.assign(file=file,index=a.index))
    d=d.merge(pd.concat(answers),on=keys+['image_id'],validate='1:1')
    d['label']=d.answer_bn.str.strip()
    pred=pd.read_csv('runs/byt5-pilot/predictions-adapted.csv',keep_default_na=False)
    for style in styles:
        p=pred[pred['style']==style].copy()
        p['index']=p['index'].astype(float).astype(int)
        p=p.rename(columns={'source':style,'pred':'norm_'+style})
        cols=keys+['target',style]
        d=d.merge(p[cols+['norm_'+style]],how='left',on=cols,validate='1:1')
    assert d.groupby('pixels').split.nunique().max()==1
    tr,va=[d[d.split==s].reset_index(drop=True) for s in ['train','validation']]
    assert (len(tr),len(va))==(3167,333)
    assert va[['norm_'+s for s in styles]].notna().all().all()
    return tr,va

def digest(tr,va):
    h=hashlib.sha256()
    for df in [tr,va]:
        h.update(df.to_csv(index=False).encode())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()

@torch.inference_mode()
def build(tr,va):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net=torchvision.models.resnet18()
    net.load_state_dict(torch.load('models/resnet18-f37072fd.pth',map_location='cpu',weights_only=True))
    net.fc=torch.nn.Identity()
    net.to(device).eval()
    transform=torchvision.models.ResNet18_Weights.DEFAULT.transforms()
    by_image=pd.concat([tr,va]).drop_duplicates('pixels')
    images={}
    for file,rows in by_image.groupby('file'):
        wanted=dict(zip(rows['index'],rows.pixels))
        idx=0
        for batch in pq.ParquetFile(Path('data/raw/BanglaMedVQA')/file).iter_batches(48,columns=['image']):
            names,x=[],[]
            for row in batch.column(0).to_pylist():
                if idx in wanted:
                    with Image.open(io.BytesIO(row['bytes'])) as im:
                        rgb=im.convert('RGB')
                        assert hashlib.sha256(str(im.size).encode()+rgb.tobytes()).hexdigest()==wanted[idx]
                        x.append(transform(rgb))
                        names.append(wanted[idx])
                idx+=1
            if names:
                images.update(zip(names,net(torch.stack(x).to(device)).cpu()))
        print(file,len(images),flush=True)
    del net
    gc.collect()
    tok=AutoTokenizer.from_pretrained('models/xlm-roberta-base',local_files_only=True)
    model=AutoModel.from_pretrained('models/xlm-roberta-base',add_pooling_layer=False,local_files_only=True).to(device).eval()
    fields=['target',*styles,'norm_standard','norm_alternate']
    texts=sorted(set(tr.target).union(*(va[c] for c in fields)),key=lambda x:(len(x),x))
    vectors={}
    for i in range(0,len(texts),48):
        b=texts[i:i+48]
        inputs=tok(b,padding=True,return_tensors='pt').to(device)
        hidden=model(**inputs).last_hidden_state
        mask=inputs.attention_mask.unsqueeze(-1)
        vec=(hidden*mask).sum(1)/mask.sum(1)
        vectors.update(zip(b,vec.cpu()))
    print('Unique strings:',len(vectors),flush=True)
    cache={'signature':digest(tr,va)}
    for stage,df in [('train',tr),('val',va)]:
        cache[stage]={'image':torch.stack([images[k] for k in df.pixels])}
        for key in (['target'] if stage=='train' else fields):
            cache[stage][key]=torch.stack([vectors[k] for k in df[key]])
    torch.save(cache,out/'features.pt')

def features(tr,va):
    path=out/'features.pt'
    cache=torch.load(path,weights_only=True,map_location='cpu') if path.exists() else {}
    if cache.get('signature')!=digest(tr,va):
        build(tr,va)
        cache=torch.load(path,weights_only=True,map_location='cpu')
    for stage in ['train','val']:
        for k,x in cache[stage].items():
            assert torch.isfinite(x).all() and x.size(1)==(512 if k=='image' else 768)
    return cache

if __name__=='__main__':
    torch.set_num_threads(3)
    features(*load_data())
