"""Frozen TorchXRayVision CheXpert DenseNet features. No NIH-specific pretraining requested."""
import pickle,hashlib,io,subprocess,collections
from pathlib import Path
import torch,torchvision
from torch import nn
from PIL import Image
import pyarrow.parquet as pq
import pandas as pd
from vqa_features import load_data
folder=Path('runs/vision')
folder.mkdir(parents=True,exist_ok=True)
url='https://github.com/mlmed/torchxrayvision/releases/download/v1/chex-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt'
sha='1a914ae802170187a4852e594708206c12468eeeefd66aa4e8e26141649d61a4'

# Legacy PyTorch container includes module metadata. Read only these exact types,
# map custom classes to inert containers, then copy weights to torchvision.
class Reader(pickle.Unpickler):
    def find_class(self,module,name):
        if module=='torchxrayvision.models' and name in ('DenseNet','_DenseBlock','_DenseLayer','_Transition'):
            return nn.Module
        for cls in [nn.Conv2d,nn.Linear,nn.Sequential,nn.MaxPool2d,nn.AvgPool2d,nn.BatchNorm2d,nn.ReLU,
                    collections.OrderedDict,torch._utils._rebuild_parameter,torch._utils._rebuild_tensor_v2]:
            if (cls.__module__,cls.__name__)==(module,name):return cls
        if module=='torch' and name in ('FloatStorage','LongStorage'):return getattr(torch,name)
        raise pickle.UnpicklingError((module,name))
class Restricted:
    Unpickler=Reader
    @staticmethod
    def load(f,**kwargs):return Reader(f,**kwargs).load()
def encoder():
    file=Path('models/chex.pt')
    if not file.exists():
        subprocess.run(['curl','-fsSL','--retry','3',url,'-o',str(file)],check=True)
    if hashlib.sha256(file.read_bytes()).hexdigest()!=sha:
        raise ValueError('Unexpected CheXpert checkpoint digest')
    old=torch.load(file,map_location='cpu',pickle_module=Restricted,weights_only=False)
    net=torchvision.models.densenet121(num_classes=18)
    net.features.conv0=nn.Conv2d(1,64,7,2,3,bias=False)
    net.load_state_dict(old.state_dict(),strict=True)
    return net.eval()

@torch.inference_mode()
def extract(tr,va):
    path=folder/'chest.pt'
    if path.exists():
        saved=torch.load(path,weights_only=True)
    else:
        device='cuda' if torch.cuda.is_available() else 'cpu'
        net=encoder().to(device)
        saved={}
        # Keep only the 11 classifier outputs trained in the CheXpert release.
        cols=[0,1,3,4,7,8,10,14,15,16,17]
        for file,group in pd.concat([tr,va]).drop_duplicates('pixels').groupby('file'):
            assert file.startswith('chest_xray_train')
            wanted=dict(zip(group['index'],group.pixels))
            index=0
            for batch in pq.ParquetFile(Path('data/raw/BanglaMedVQA')/file).iter_batches(48,columns=['image']):
                imgs,names=[],[]
                for item in batch.column(0).to_pylist():
                    if index in wanted:
                        with Image.open(io.BytesIO(item['bytes'])) as im:
                            assert hashlib.sha256(str(im.size).encode()+im.convert('RGB').tobytes()).hexdigest()==wanted[index]
                            imgs.append(torchvision.transforms.functional.pil_to_tensor(im.convert('L')))
                            names.append(wanted[index])
                    index+=1
                if not names: continue
                x=torch.stack(imgs).to(device).float()
                x=nn.functional.interpolate(x,size=(224,224),mode='bilinear',antialias=True,align_corners=False)
                feats=net.features((x/255*2-1)*1024).relu().mean((2,3))
                y=torch.cat([feats,net.classifier(feats)[:,cols]],1).cpu()
                saved.update(zip(names,y))
            print('Encoded',len(saved),flush=True)
        torch.save(saved,path)
    return tuple(torch.stack([saved[k] for k in df.pixels]) for df in (tr,va))
if __name__=='__main__':
    torch.set_num_threads(3)
    for x in extract(*load_data()):print(x.shape,x.isfinite().all(),x[:,-11:].std(0))
