"""Offline CPU forward passes on a training example. No learning or predictions."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import gc, io
import torch, torchvision, flwr
from flwr.server.strategy import FedAvg
import pyarrow.parquet as pq
from PIL import Image
from pathlib import Path
from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer

torch.set_num_threads(2)
torch.set_grad_enabled(False)
sample=next(pq.ParquetFile(sorted(Path('data/raw/BanglaMedVQA').glob('*train*.parquet'))[0]).iter_batches(batch_size=1)).to_pylist()[0]
image=Image.open(io.BytesIO(sample['image']['bytes'])).convert('RGB')
net=torchvision.models.resnet18()
net.load_state_dict(torch.load('models/resnet18-f37072fd.pth',weights_only=True,map_location='cpu'))
net.fc=torch.nn.Identity()
v=net.eval()(torchvision.models.ResNet18_Weights.DEFAULT.transforms()(image).unsqueeze(0))
assert v.shape==(1,512)
print('ResNet-18',v.shape,flush=True)
del net
gc.collect()
path='models/xlm-roberta-base'
net=AutoModel.from_pretrained(path,add_pooling_layer=False).eval()
q=net(**AutoTokenizer.from_pretrained(path)(sample['question_bn'],return_tensors='pt')).last_hidden_state[:,0]
features=torch.cat([v,q],dim=1)
assert features.shape==(1,1280) and torch.isfinite(features).all()
print('Image and question features',features.shape,flush=True)
del net
gc.collect()
path='models/byt5-small'
net=AutoModelForSeq2SeqLM.from_pretrained(path).eval()
tokens=AutoTokenizer.from_pretrained(path)('shomossha',return_tensors='pt')
logits=net(**tokens,decoder_input_ids=torch.tensor([[0]])).logits
assert torch.isfinite(logits).all()
print('ByT5',logits.shape)
print('Flower',flwr.__version__,FedAvg(min_fit_clients=4,min_available_clients=4))
print('CUDA available',torch.cuda.is_available())
