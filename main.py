"""Run the ORACLE CDLDM/CDLDM-T pipeline or individual stages."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from rff_classifier import OracleClassifier, accuracy, fit, read_xy, seed_all
from data_preprocessing import bounds_apply, bounds_fit, pack_signal_inputs
from dispersive_loss import cdldm_objective
from cdldm import OracleDenoiser, SignalAE
from config import CLASSIFIER, GENERATOR, TARGET, SOURCE, PCA_DIM

def adam(model, *, autoencoder=False):
    return torch.optim.Adam(model.parameters(),lr=GENERATOR['ae_lr' if autoencoder else 'lr'])

def batches(*arrays, batch_size, seed):
    return DataLoader(TensorDataset(*(torch.from_numpy(x) for x in arrays)),
                      batch_size=batch_size, shuffle=True,
                      generator=torch.Generator().manual_seed(seed))

def partition_of(data):
    manifest=json.loads((data/'support_indices.json').read_text(encoding='utf-8'))
    return manifest.get('partition','P1'),int(manifest['seed'])

def load_artifact(path, expected):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck.get('kind')!=expected:
        raise ValueError(f'{path} is not a {expected} artifact')
    return ck

def save_artifact(path, obj):
    with path.open('xb') as f:
        torch.save(obj,f)

def fit_ae(data, seed, device):
    seed_all(seed)
    x,_ = read_xy(data/'source.npz')
    bounds=bounds_fit(x)
    x=bounds_apply(x,*bounds)
    model=SignalAE(latent_dim=GENERATOR['latent_dim']).to(device).train()
    optimizer=adam(model,autoencoder=True)
    dl=batches(x,batch_size=GENERATOR['batch_size'],seed=seed)
    for _ in range(GENERATOR['ae_epochs']):
        for (a,) in dl:
            a=a.to(device)
            optimizer.zero_grad(set_to_none=True)
            (model(a)-a).flatten(1).square().sum(1).mean().backward()
            optimizer.step()
    return dict(kind='oracle_ae',state=model.cpu().state_dict(),bounds=bounds,
                latent_dim=GENERATOR['latent_dim'],partition=partition_of(data)[0])

def _load_ae(ck,device):
    m=SignalAE(latent_dim=ck['latent_dim']).to(device)
    m.load_state_dict(ck['state'])
    return m.eval().requires_grad_(False)

def schedule(device, count=None):
    t=GENERATOR['timesteps'] if count is None else count
    beta=torch.linspace(GENERATOR['beta_start'],GENERATOR['beta_end'],t,device=device)
    alpha=1-beta
    return beta,alpha,alpha.cumprod(0)

def fit_diffusion(data, ae_ck, seed, device):
    seed_all(seed)
    x,y=read_xy(data/'support.npz')
    partition=partition_of(data)[0]
    if partition!=ae_ck['partition']:
        raise ValueError('AE and target device partitions differ')
    if set(y.tolist())!=set(range(len(TARGET))):
        raise ValueError('Target support does not contain all six devices')
    target_bounds=bounds_fit(x)
    ae=_load_ae(ae_ck,device)
    with torch.no_grad():
        latent=ae.encode(torch.from_numpy(bounds_apply(x,*target_bounds)).to(device)).cpu().numpy()
    model=OracleDenoiser(latent_dim=ae_ck['latent_dim'],classes=len(TARGET)).to(device).train()
    optimizer=adam(model)
    beta,_,alpha_bar=schedule(device)
    dl=batches(latent,y,batch_size=GENERATOR['batch_size'],seed=seed)
    for _ in range(GENERATOR['diffusion_epochs']):
        for z,labels in dl:
            z,labels=z.to(device),labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            cdldm_objective(model,z,labels,alpha_bar,tau=GENERATOR['tau'],
                            lambda_disp=GENERATOR['lambda']).total.backward()
            optimizer.step()
    return dict(kind='oracle_diffusion',state=model.cpu().state_dict(),
                latent_dim=ae_ck['latent_dim'],target_bounds=target_bounds,
                beta=beta.cpu(), partition=partition)

@torch.inference_mode()
def reverse_sample(model, labels, beta, shape, rng):
    """Historical fixed-beta variance convention; no injected noise at t=1."""
    alpha=1-beta
    abar=alpha.cumprod(0)
    z=torch.randn((len(labels),*shape),generator=rng,device=labels.device)
    steps=len(beta)
    for t in range(steps,0,-1):
        i=t-1
        times=torch.full((len(labels),),t/steps,device=labels.device,dtype=z.dtype)
        eps=model(z,times,labels)
        z=(z-beta[i]/torch.sqrt(1-abar[i])*eps)/alpha[i].sqrt()
        if t>1:
            z=z+beta[i].sqrt()*torch.randn(z.shape,device=z.device,generator=rng)
    return z

@torch.inference_mode()
def generate(ae_ck, diff_ck, seed, device, count=None):
    if ae_ck['partition']!=diff_ck['partition'] or ae_ck['latent_dim']!=diff_ck['latent_dim']:
        raise ValueError('AE and diffusion checkpoint protocol do not match')
    ae=_load_ae(ae_ck,device)
    model=OracleDenoiser(latent_dim=diff_ck['latent_dim'],classes=len(TARGET)).to(device)
    model.load_state_dict(diff_ck['state'])
    model.eval()
    n=GENERATOR['generated_per_class'] if count is None else count
    rng=torch.Generator(device=device).manual_seed(seed)
    labels=torch.arange(len(TARGET),device=device).repeat_interleave(n)
    shape=ae.encode(torch.zeros((1,2,1024),device=device)).shape[1:]
    beta=diff_ck['beta'].to(device)
    z=reverse_sample(model,labels,beta,shape,rng)
    g=ae.decode(z).cpu().numpy()
    lo,hi=diff_ck['target_bounds']
    # Export raw I/Q coordinates so classifier and independent evaluator can
    # share exactly the same signals without guessing their amplitude units.
    return (g*(hi-lo)+lo).astype(np.float32), labels.cpu().numpy()

def save_signals(path,g,y):
    with path.open('xb') as f:
        np.savez(f,x=g,y=y)

def run_all(data,out,method,device,seed,eval_test):
    out.mkdir(parents=True,exist_ok=False)
    use_scratch=method in ('CDLDM','both')
    use_transfer=method in ('CDLDM-T','both')
    extractor_state=None
    if use_transfer:
        sx,sy=read_xy(data/'source.npz')
        src_bounds=bounds_fit(sx)
        classifier=fit(bounds_apply(sx,*src_bounds),sy,classes=len(SOURCE),
                       epochs=CLASSIFIER['source_epochs'],batch_size=CLASSIFIER['source_batch'],
                       device=device,seed=seed)
        extractor_state=classifier.cpu().extractor.state_dict()
        save_artifact(out/'source_classifier.pt',
                      dict(stage='pretrain',state=classifier.state_dict(),bounds=src_bounds,seed=seed))
    ae=fit_ae(data,seed,device)
    save_artifact(out/'source_ae.pt',ae)
    diffusion=fit_diffusion(data,ae,seed,device)
    save_artifact(out/'target_diffusion.pt',diffusion)
    g,gy=generate(ae,diffusion,seed,device)
    save_signals(out/'generated.npz',g,gy)
    x,y=read_xy(data/'support.npz')
    bounds=bounds_fit(x)
    aug_x=bounds_apply(np.concatenate([x,g]),*bounds)
    aug_y=np.concatenate([y,gy])
    for name, do_run, init in [('CDLDM',use_scratch,None),('CDLDM-T',use_transfer,extractor_state)]:
        if not do_run:
            continue
        model=fit(aug_x,aug_y,classes=len(TARGET), epochs=CLASSIFIER['target_epochs'],
                  batch_size=CLASSIFIER['target_batch'],device=device,seed=seed,
                  extractor_state=init)
        save_artifact(out/(name+'.pt'),dict(stage='finetune',state=model.cpu().state_dict(),
                                           bounds=bounds,seed=seed))
        if eval_test:
            tx,ty=read_xy(data/'test.npz')
            print(f'{name} test accuracy: {accuracy(model.to(device),bounds_apply(tx,*bounds),ty,device):.8f}')


def evaluate_quality(data, generated, evaluator, *, pca_dim, seed, evaluator_seed, device):
    # Keep intermediate features/private I/Q transient. Report only to stdout.
    from independent_evaluator import main as evaluator_cli
    from generation_metrics import main as metrics_cli
    with TemporaryDirectory(prefix='oracle_quality_') as temp:
        td=Path(temp)
        support=data/'support.npz'
        signal=td/'signal_inputs.npz'
        features=td/'features.npz'
        pack_signal_inputs(support,generated,signal,'raw')
        evaluator_cli(['export','--pool',str(data/'pool.npz'),'--support',str(support),
                       '--checkpoint',str(evaluator),'--generated',str(generated),
                       '--out',str(features),'--seed',str(evaluator_seed),'--device',device])
        metrics_cli(['--signal-npz',str(signal),'--feature-npz',str(features),
                     '--seed',str(seed),'--pca-dim',str(pca_dim)])


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub=p.add_subparsers(dest='action',required=True)
    for name in ('run','ae','diffusion','generate'):
        s=sub.add_parser(name)
        s.add_argument('--out',type=Path,required=True)
        s.add_argument('--device',default='cpu')
        s.add_argument('--seed',type=int,required=(name=='generate'))
        if name!='generate':
            s.add_argument('--data',type=Path,required=True)
        if name in ('diffusion','generate'):
            s.add_argument('--ae',type=Path,required=True)
        if name=='generate':
            s.add_argument('--diffusion',type=Path,required=True)
        if name=='run':
            s.add_argument('--method',choices=('CDLDM','CDLDM-T','both'),default='both')
            s.add_argument('--evaluate-test',action='store_true')
    q=sub.add_parser('quality')
    q.add_argument('--data',type=Path,required=True)
    q.add_argument('--generated',type=Path,required=True)
    q.add_argument('--evaluator',type=Path,required=True)
    q.add_argument('--pca-dim',type=int,default=PCA_DIM)
    q.add_argument('--seed',type=int)
    q.add_argument('--evaluator-seed',type=int,default=20260906)
    q.add_argument('--device',default='cpu')
    a=p.parse_args()
    if a.action=='quality':
        seed=a.seed if a.seed is not None else partition_of(a.data)[1]
        return evaluate_quality(a.data,a.generated,a.evaluator,pca_dim=a.pca_dim,
                                seed=seed,evaluator_seed=a.evaluator_seed,device=a.device)
    if a.out.exists():
        p.error('output already exists')
    seed=a.seed if a.seed is not None else partition_of(a.data)[1]
    if a.action=='run':
        run_all(a.data,a.out,a.method,a.device,seed,a.evaluate_test)
    elif a.action=='ae':
        save_artifact(a.out,fit_ae(a.data,seed,a.device))
    elif a.action=='diffusion':
        save_artifact(a.out,fit_diffusion(a.data,load_artifact(a.ae,'oracle_ae'),seed,a.device))
    else:
        g,y=generate(load_artifact(a.ae,'oracle_ae'),load_artifact(a.diffusion,'oracle_diffusion'),seed,a.device)
        save_signals(a.out,g,y)

if __name__=='__main__':
    main()

