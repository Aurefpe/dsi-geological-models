"""Train prior-only 2D autoencoders. See README.md for the run protocol."""
import argparse
import csv
import hashlib
import json
import os
import pickle
import platform
import random
import shutil
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import sklearn
from sklearn.preprocessing import MinMaxScaler
from config import (
    ACTION, MODE, RUN, DATA, ROOT, OUTPUT, DAYS, STEPS, N, TRAIN_SIZE,
    VALIDATION_SIZE, CONCEPTS, PHASES, PREFIX, BATCH, SEED, HIDDEN, LATENT,
    LR, EPOCHS, PATIENCE, LR_PATIENCE, LR_FACTOR, GRAD_CLIP, PLOT_DPI,
)
from prepare_inputs import load_rates


def require(test,msg):
    if not test:
        raise ValueError(msg)

def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()

def tag(c,p):
    name = 'ALL' if c=='ALL' else 'DIR-'+('00' if p=='oil' and c=='0' else c)
    return name+('_oil_RAE' if p=='oil' else '_WAT_RAE')

def leaf(c,p):
    return ('Pooled' if c=='ALL' else ('Oil_sep' if p=='oil' else 'Wat_Sep'))

def variables(p):
    return [f'{PREFIX[p]}_P{i}' for i in range(1,6)]

def prior_path(c):
    return DATA / f"prior_{c}.npz"


def split(groups, seed):
    """Restart the RNG per network; draw once per concept in pooled mode."""
    rng = np.random.default_rng(seed)
    parts = [[], [], []]
    for j, _ in enumerate(groups):
        sets = np.split(rng.permutation(N), [TRAIN_SIZE, TRAIN_SIZE + VALIDATION_SIZE])
        for part, ids in zip(parts, sets):
            part.append(ids + j * N)
    result = tuple(np.sort(np.concatenate(part)) for part in parts)
    np.testing.assert_array_equal(np.sort(np.concatenate(result)), np.arange(N * len(groups)))
    return result


def normalize(x,indices):
    tr,va,te=indices
    scaler=MinMaxScaler(feature_range=(-1,1),clip=False)
    scaler.fit(x[tr].reshape(-1,5))
    y=scaler.transform(x.reshape(-1,5)).reshape(x.shape)
    require(np.isfinite(y).all(),'Invalid scaled rates')
    counts={k:int((np.abs(y[idx])>1+1e-8).sum()) for k,idx in zip(('train','validation','test'),indices)}
    return scaler,y.astype('float32'),counts

def write_csv(path,rows):
    with open(path,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

# Network parameter names match the inference code.
def make_net():
    import torch.nn as nn
    class RecurrentAutoencoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_t=len(DAYS)
            self.encoder_lstm=nn.LSTM(5,HIDDEN,batch_first=True)
            self.flatten=nn.Flatten()
            self.encoder_dense=nn.Linear(self.n_t*HIDDEN,LATENT)
            self.decoder_input_fc=nn.Linear(LATENT,HIDDEN)
            self.decoder_lstm1=nn.LSTM(HIDDEN,HIDDEN,batch_first=True)
            self.decoder_lstm2=nn.LSTM(HIDDEN,HIDDEN,batch_first=True)
            self.decoder_lstm3=nn.LSTM(HIDDEN,HIDDEN,batch_first=True)
            self.decoder_dense=nn.Linear(HIDDEN,5)
            self.tanh=nn.Tanh()
        def get_latent(self,x):
            return self.encoder_dense(self.flatten(self.encoder_lstm(x)[0]))
        def decode_latent(self,z):
            x=self.decoder_input_fc(z[:,None,:].repeat(1,self.n_t,1))
            for layer in (self.decoder_lstm1,self.decoder_lstm2,self.decoder_lstm3):
                x=layer(x)[0]
            return self.tanh(self.decoder_dense(x))
        def forward(self,x):
            return self.decode_latent(self.get_latent(x))
    return RecurrentAutoencoder()

def plots(base,history,x,rec,te,labels,cols,groups):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    for k in ('train','validation'):
        ax.semilogy([r['epoch'] for r in history],[r[k] for r in history],label=k)
    ax.set(xlabel='Epoch',ylabel='Scaled MSE'); ax.legend(); fig.tight_layout()
    fig.savefig(base+'_loss.png',dpi=PLOT_DPI); plt.close(fig)
    for j,col in enumerate(cols):
        fig,axes=plt.subplots(1,len(groups),figsize=(4.2*len(groups),3.6),sharey=True,squeeze=False)
        for c,ax in zip(groups,axes[0]):
            ids=te[labels[te]==c]
            for arr,color,lab,ls in [(x,'#32465b','Simulator','--'),(rec,'#00796b','RAE','-')]:
                lo,mid,hi=np.percentile(arr[ids,:,j],[5,50,95],axis=0)
                ax.fill_between(DAYS,lo,hi,color=color,alpha=.15)
                ax.plot(DAYS,mid,ls,color=color,label=lab)
            ax.axvline(3900,ls=':',color='0.5')
            ax.set(title=f'{col} | {c}° | test',xlabel='Time (days)')
        axes[0,0].legend(); axes[0,0].set_ylabel('P50 and P5–P95 (m³/day)')
        fig.tight_layout(); fig.savefig(base+'_'+col+'.png',dpi=PLOT_DPI); plt.close(fig)

def fit_one(root,c,p,groups,x,hashes,action,mode):
    name=tag(c,p)
    labels=np.repeat(np.asarray(groups),N); ids=np.tile(np.arange(N),len(groups))
    idx=split(groups,SEED)
    tr,va,te=idx
    scaler,y,counts=normalize(x,idx)
    print(name,x.shape,'split:',*(len(a) for a in idx),'outside [-1,1]:',counts)
    if action=='check':return
    import torch
    from torch.utils.data import DataLoader
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    folder=root/leaf(c,p);folder.mkdir(exist_ok=True)
    base=str(folder/name)
    model=make_net().to(device)
    opt=torch.optim.Adam(model.parameters(),lr=LR)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=LR_FACTOR,patience=LR_PATIENCE)
    loss_fn=torch.nn.MSELoss()
    train=DataLoader(torch.from_numpy(y[tr]),batch_size=BATCH,shuffle=True,generator=torch.Generator().manual_seed(SEED))
    val=DataLoader(torch.from_numpy(y[va]),batch_size=BATCH,shuffle=False)
    def epoch_loss(loader,training):
        model.train(training)
        total=0.
        with torch.set_grad_enabled(training):
            for batch in loader:
                batch=batch.to(device)
                if training: opt.zero_grad()
                loss=loss_fn(model(batch),batch)
                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP,error_if_nonfinite=True)
                    opt.step()
                total+=float(loss.detach())*len(batch)
        return total/len(loader.dataset)
    begin=time.perf_counter(); hist=[]; best=float('inf'); best_epoch=0
    for ep in range(1,(1 if action=='smoke' else EPOCHS)+1):
        lr=opt.param_groups[0]['lr']
        tl=epoch_loss(train,True); vl=epoch_loss(val,False)
        require(np.isfinite([tl,vl]).all(),'Non-finite loss')
        scheduler.step(vl)
        hist.append(dict(epoch=ep,train=tl,validation=vl,learning_rate=lr))
        if vl<best:
            best=vl; best_epoch=ep
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            torch.save(state,base+'_final.pt')
        if ep==1 or ep%100==0: print(name,ep,tl,vl,'best',best)
        if ep-best_epoch>=PATIENCE: break
    elapsed=time.perf_counter()-begin
    model.load_state_dict(state); model.eval()
    require(sum(q.numel() for q in model.parameters()) > 0, 'Empty network')
    zs=[]; recon=[]
    with torch.no_grad():
        for batch in torch.from_numpy(y).split(BATCH):
            z=model.get_latent(batch.to(device)); r=model.decode_latent(z)
            require(torch.isfinite(z).all().item() and torch.isfinite(r).all().item(),'Nonfinite inference')
            zs.append(z.cpu().numpy()); recon.append(r.cpu().numpy())
    z=np.concatenate(zs)
    rec=scaler.inverse_transform(np.concatenate(recon).reshape(-1,5)).reshape(x.shape)
    nclip=int((rec<0).sum()); rec=np.maximum(rec,0.)
    cols=variables(p)
    with open(base+'_scaler.pkl','wb') as f: pickle.dump(scaler,f)
    np.savez(base+'_split.npz',train=tr,val=va,test=te,seed=SEED,fractions=[TRAIN_SIZE/N,VALIDATION_SIZE/N],
             variables=cols,concepts=groups,concept_id=labels,member_id=ids,
             prior_files=[prior_path(g).name for g in groups],time_days=DAYS)
    # Pooled residuals are for pooled diagnostics only, never for concept-specific DSI.
    np.savez(base+('_crec.npz' if mode=='separate' else '_pooled_residuals.npz'),
             residuals=x[te]-rec[te],test=te,variables=cols,concept_id=labels[te],
             member_id=ids[te],concepts=groups,n_t=len(DAYS),time_days=DAYS,units='m3/day')
    if mode == 'separate':
        # Uncentered second moment in well-major order. Subset for each fold later.
        residual = (x[te] - rec[te])[:, STEPS, :].transpose(2, 1, 0).reshape(-1, len(te))
        np.save(base+'_C_rec_history.npy', residual @ residual.T / len(te))
    for k,a in [('latent',z),('reconstructed_original',rec),('data_prior_original',x),('concept_id',labels)]:
        np.save(base+'_'+k+'.npy',a)
    write_csv(base+'_history.csv',hist)
    rows=[]
    for g in groups:
        for subset,inds in zip(('train','validation','test'),idx):
            take=inds[labels[inds]==g]
            for window,steps in [('full',np.arange(len(DAYS))),('observed',STEPS)]:
                err=(x[take]-rec[take])[:,steps,:]
                for j,v in enumerate(cols):
                    e=err[:,:,j]
                    rows.append(dict(concept=g,variable=v,split=subset,window=window,n=len(take),
                                     rmse=float(np.sqrt(np.mean(e**2))),bias_true_minus_decoded=float(e.mean()),
                                     outside_range=int((np.abs(y[take][:,steps,j])>1+1e-6).sum())))
    write_csv(base+'_metrics.csv',rows)
    if action == 'train':
        plots(base,hist,x,rec,te,labels,cols,groups)
    meta=dict(action=action,mode=mode,source='npz',concepts=groups,phase=p,variables=cols,
              data_sha256=hashes,seed=SEED,split='generated',
              device=str(device),torch=str(torch.__version__),sklearn=sklearn.__version__,numpy=np.__version__,
              python=platform.python_version(),parameters=sum(q.numel() for q in model.parameters()),
              latent=LATENT,hidden=HIDDEN,batch=BATCH,lr=LR,patience=PATIENCE,epochs=len(hist),
              best_epoch=best_epoch,best_val=best,training_seconds=elapsed,output_clipped=nclip,
              outside_range=counts,time_days=DAYS.tolist(),obs_steps=STEPS.tolist(),training_only_scaler=True)
    Path(base+'_manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('Saved',base,'best epoch',best_epoch)


def run(action, mode, run_id):
    require(0 < TRAIN_SIZE < TRAIN_SIZE + VALIDATION_SIZE < N, "Invalid split")
    require(run_id and all(c.isalnum() or c in "-_" for c in run_id), "Invalid run name")
    root = OUTPUT / f"{mode}_{action}_{run_id}"
    jobs = [(c, [c]) for c in CONCEPTS] if mode == "separate" else [("ALL", list(CONCEPTS))]
    if action != "check":
        import torch
        print("PyTorch", torch.__version__, "CUDA", torch.cuda.is_available())
        root.mkdir(parents=True, exist_ok=False)
        for script in (Path(__file__), ROOT / "config.py", ROOT / "prepare_inputs.py"):
            shutil.copyfile(script, root / script.name)
    if action == "smoke":
        jobs = jobs[:1]
    for c, groups in jobs:
        hashes = {g: sha(prior_path(g)) for g in groups}
        data = np.concatenate([load_rates("prior_" + g) for g in groups])
        require(data.min() >= 0, "Negative prior rate")
        for phase in PHASES:
            x = data[:, :, :5] if phase == "oil" else data[:, :, 5:]
            fit_one(root, c, phase, groups, x, hashes, action, mode)
    if action != "check":
        (root / "COMPLETE").write_text(action, encoding="utf-8")
        print("Completed:", root)
    else:
        print(mode, "checks passed. No training performed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=["check", "smoke", "train"], default=ACTION)
    parser.add_argument("--mode", choices=["separate", "pooled", "both"], default=MODE)
    parser.add_argument("--run", default=RUN)
    args = parser.parse_args()
    require(args.action in ("check", "smoke", "train"), "Invalid ACTION")
    require(args.mode in ("separate", "pooled", "both"), "Invalid MODE")
    modes = ("separate", "pooled") if args.mode == "both" else (args.mode,)
    for mode in modes:
        run(args.action, mode, args.run)


if __name__ == "__main__":
    main()
