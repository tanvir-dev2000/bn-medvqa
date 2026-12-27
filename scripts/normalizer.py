"""First stage of the normalization pilot. Run from the repository root."""
import csv, json, random, time, unicodedata, hashlib
from pathlib import Path
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, Adafactor
from torch.nn.utils.rnn import pad_sequence

seed = 711
run = Path('runs/byt5-pilot')
base = Path('models/byt5-small')
run.mkdir(exist_ok=True,parents=True)
def clean(s):
    return ' '.join(unicodedata.normalize('NFC',s).split())
def load_pairs(split):
    with open(f'data/processed/pairs_{split}.csv') as f:
        return [(clean(r['banglish']),clean(r['bangla'])) for r in csv.DictReader(f)]
def encode(text):
    return torch.tensor([b+3 for b in text.encode()]+[1],dtype=torch.long)
def tune(source,pairs,stage,steps,lr,batch=8):
    torch.manual_seed(seed)
    rng=random.Random(seed)
    model=AutoModelForSeq2SeqLM.from_pretrained(source,local_files_only=True).cuda().train()
    optimizer=Adafactor(model.parameters(),lr=lr,scale_parameter=False,relative_step=False,warmup_init=False)
    order=list(range(len(pairs)))
    rng.shuffle(order)
    examples=[(encode(x),encode(y)) for x,y in pairs]
    start=time.monotonic()
    trace=[]
    with (run/f'{stage}.csv').open('w',buffering=1) as f:
        writer=csv.writer(f)
        writer.writerow(['step','loss','seconds'])
        for i in range(steps):
            rows=[examples[order[j%len(order)]] for j in range(i*batch,(i+1)*batch)]
            x=pad_sequence([r[0] for r in rows],batch_first=True).cuda()
            y=pad_sequence([r[1] for r in rows],batch_first=True,padding_value=-100).cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=model(input_ids=x,attention_mask=x.ne(0),labels=y,use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            trace.append(loss.item())
            writer.writerow([i+1,trace[-1],round(time.monotonic()-start,2)])
            if i==0 or (i+1)%50==0:
                print(stage,i+1,round(sum(trace[-25:])/len(trace[-25:]),4),round(time.monotonic()-start,1),flush=True)
    model.save_pretrained(run/stage)
    AutoTokenizer.from_pretrained(base,local_files_only=True).save_pretrained(run/stage)
    return dict(steps=steps,batch=batch,learning_rate=lr,eligible=len(pairs),unique_rows=min(len(pairs),steps*batch),
                first25=sum(trace[:25])/25,last25=sum(trace[-25:])/25,seconds=round(time.monotonic()-start,1),
                peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':
    assert torch.cuda.is_bf16_supported()
    tok=AutoTokenizer.from_pretrained(base)
    pairs=[(x,y) for x,y in load_pairs('train') if len(x.encode())<=96 and len(y.encode())<=192]
    assert all(tok(t).input_ids==encode(t).tolist() for row in pairs[:10] for t in row)
    stats=tune(base,pairs,'general',400,0.0005)
    (run/'general.json').write_text(json.dumps(stats,indent=2))
