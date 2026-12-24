"""ORACLE supervised classifier, revised manuscript Tables II–III.
Requires PyTorch and NumPy. These commands only run training when invoked.
  python rff_classifier.py pretrain --data ./prepared --out ./source.pt --seed 30
  python rff_classifier.py finetune --data ./prepared --source ./source.pt --out ./target.pt --seed 30
  python rff_classifier.py finetune --data ./prepared --source ./source.pt --generated ./g.npz --out ./target.pt --seed 30
  python rff_classifier.py evaluate --data ./prepared --checkpoint ./target.pt --split test
Omit --source for training from scratch. Generated NPZ contains x/y (raw
coordinates by default) or arrays keyed 0..5; use --generated-space
support-minmax only for synthesis already normalized with this support's bounds.
Model selection is final epoch; train/validation/test files are not mixed.
"""
import argparse
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from data_preprocessing import bounds_fit, bounds_apply
from config import IQ_LEN, SOURCE, TARGET, CLASSIFIER, GENERATOR

class ComplexConv1d(nn.Module):
    def __init__(self, in_complex, out_complex):
        super().__init__()
        self.real = nn.Conv1d(in_complex, out_complex, 3, padding=1)
        self.imag = nn.Conv1d(in_complex, out_complex, 3, padding=1)

    def forward(self, x):
        i, q = x.chunk(2, dim=1)
        return torch.cat((self.real(i)-self.imag(q), self.real(q)+self.imag(i)), dim=1)

class OracleClassifier(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.extractor = nn.Sequential(*[
            nn.Sequential(ComplexConv1d(1 if n == 0 else 32,32),
                          nn.LeakyReLU(0.2),nn.BatchNorm1d(64),nn.MaxPool1d(2))
            for n in range(9)], nn.Flatten(), nn.Linear(128,1024),
            nn.BatchNorm1d(1024), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(1024,512),nn.BatchNorm1d(512),
                                  nn.LeakyReLU(0.2),nn.Dropout(CLASSIFIER['dropout']),
                                  nn.Linear(512,classes))

    def forward(self, x):
        return self.head(self.extractor(x))

def verify_xy(x,y):
    x=np.asarray(x,dtype=np.float32); y=np.asarray(y,dtype=np.int64)
    if x.ndim!=3 or x.shape[1:]!=(2,IQ_LEN) or y.shape!=(len(x),) or not len(x):
        raise ValueError('Expected x=(B,2,1024) and y=(B,) with B>0')
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite I/Q')
    return x,y

def read_xy(path, gen=False):
    with np.load(path,allow_pickle=False) as d:
        if {'x','y'} <= set(d.files):
            return verify_xy(d['x'],d['y'])
        if gen and set(d.files)=={str(i) for i in range(len(TARGET))}:
            g=[d[str(i)] for i in range(len(TARGET))]
            return verify_xy(np.concatenate(g),np.repeat(np.arange(len(g)),[len(v) for v in g]))
        raise ValueError(f'Unsupported NPZ keys: {path}')

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False

def fit(x,y, *, classes, epochs,batch_size,seed,device,extractor_state=None):
    seed_all(seed)
    if set(y.tolist())!=set(range(classes)):
        raise ValueError('Training labels do not cover the expected classes')
    model=OracleClassifier(classes).to(device)
    if extractor_state is not None:
        model.extractor.load_state_dict(extractor_state,strict=True)
    dl=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),
                  batch_size=batch_size,shuffle=True, generator=torch.Generator().manual_seed(seed),
                  drop_last=(len(y)%batch_size==1))
    opt=torch.optim.Adam(model.parameters(), lr=CLASSIFIER['lr'])
    loss_fn=nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for a,b in dl:
            opt.zero_grad(set_to_none=True)
            loss_fn(model(a.to(device)),b.to(device)).backward()
            opt.step()
    return model

@torch.inference_mode()
def accuracy(model,x,y,device,batch=256):
    model.eval()
    total=0
    for i in range(0,len(x),batch):
        p=model(torch.from_numpy(x[i:i+batch]).to(device)).argmax(1).cpu().numpy()
        total += np.count_nonzero(p==y[i:i+batch])
    return total/len(y)

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    q=p.add_subparsers(dest='action',required=True)
    for key in ('pretrain','finetune','evaluate'):
        a=q.add_parser(key)
        a.add_argument('--data',type=Path,required=True);a.add_argument('--device',default='cpu')
        if key=='evaluate':
            a.add_argument('--checkpoint',type=Path,required=True)
            a.add_argument('--split',choices=('val','test'),required=True)
        else:
            a.add_argument('--out',type=Path,required=True);a.add_argument('--seed',type=int,required=True)
        if key=='finetune':
            a.add_argument('--source',type=Path);a.add_argument('--generated',type=Path)
            a.add_argument('--generated-space',choices=('raw','support-minmax'),default='raw')
    a=p.parse_args()
    if a.action=='evaluate':
        ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
        if ck['stage']!='finetune':
            p.error('evaluate requires a target classifier checkpoint')
        m=OracleClassifier(len(TARGET)).to(a.device)
        m.load_state_dict(ck['state'])
        x,y=read_xy(a.data/(a.split+'.npz'))
        print(f'{a.split} accuracy: {accuracy(m,bounds_apply(x,*ck["bounds"]),y,a.device):.8f}')
        return
    if a.out.exists():
        p.error('output already exists')
    source=a.action=='pretrain'
    classes=len(SOURCE if source else TARGET)
    phase='source' if source else 'target'
    x,y=read_xy(a.data/('source.npz' if source else 'support.npz'))
    lo,hi=bounds_fit(x); x=bounds_apply(x,lo,hi)
    ex=None
    if not source and a.source:
        ck=torch.load(a.source,map_location='cpu',weights_only=True)
        if ck['stage']!='pretrain':
            p.error('--source must be a supervised source checkpoint')
        ex={k.removeprefix('extractor.'):v for k,v in ck['state'].items() if k.startswith('extractor.')}
    if not source and a.generated:
        gx,gy=read_xy(a.generated,gen=True)
        budget=GENERATOR['generated_per_class']
        if set(gy.tolist())!=set(range(classes)) or any(np.count_nonzero(gy==c)!=budget for c in range(classes)):
            p.error(f'expected {budget} generated samples per target device')
        if a.generated_space=='raw':
            gx=bounds_apply(gx,lo,hi)
        x=np.concatenate((x,gx));y=np.concatenate((y,gy))
    model=fit(x,y,classes=classes,epochs=CLASSIFIER[phase+'_epochs'],
              batch_size=CLASSIFIER[phase+'_batch'],seed=a.seed,device=a.device,extractor_state=ex)
    with a.out.open('xb') as f:
        torch.save({'stage':a.action,'state':model.cpu().state_dict(),
                    'bounds':(lo,hi),'seed':a.seed},f)

if __name__=='__main__':
    main()

