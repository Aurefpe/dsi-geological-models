"""Drogon 34-step prior-only RAE. Spyder F5. Requires numpy, scikit-learn, torch.
'smoke' runs 1 epoch on all networks; 'train' uses
5000 epochs and restores the best validation checkpoint. Completed networks
are reused within the same run. An interrupted network restarts from epoch 1.
NPZ split indices are zero-based LOCAL rows; realization IDs are global.
"""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from pathlib import Path
import csv, hashlib, json, random, pickle
import numpy as np
from drogon_config import MASTER, GENERATED
try:
    import torch
    from torch import nn
except ModuleNotFoundError as exc:
    if exc.name != "torch": raise
    torch = None
from sklearn.preprocessing import MinMaxScaler

ACTION = "check"   # check, smoke, train
MODE = "both"      # separate, pooled, both
RUN = "v01"
HERE = GENERATED / "rae"
SEED, EPOCHS, BATCH, LR, NH, NL = 2026, 5000, 50, 1e-3, 12, 64
DEVICE = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"

class RAE(nn.Module if torch is not None else object):
    def __init__(self, n_t, n_q, n_h, n_l):
        super().__init__()
        self.n_t = n_t
        self.encoder_lstm = nn.LSTM(n_q, n_h, batch_first=True)
        self.encoder_dense = nn.Linear(n_t * n_h, n_l)
        self.decoder_lstm1 = nn.LSTM(n_l, n_h, batch_first=True)
        self.decoder_lstm2 = nn.LSTM(n_h, n_h, batch_first=True)
        self.decoder_lstm3 = nn.LSTM(n_h, n_h, batch_first=True)
        self.decoder_dense = nn.Linear(n_h, n_q)

    def encode(self, x):
        return self.encoder_dense(self.encoder_lstm(x)[0].flatten(1))

    def decode(self, z):
        x = z.unsqueeze(1).repeat(1, self.n_t, 1)
        for L in (self.decoder_lstm1, self.decoder_lstm2, self.decoder_lstm3):
            x = L(x)[0]
        return torch.tanh(self.decoder_dense(x))

    def forward(self, x):
        return self.decode(self.encode(x))


def fit(folder,X,ids,group,split,names,days,hist,seed,epochs):
    tr,va,te=[np.flatnonzero(split==i) for i in range(3)]
    sc=MinMaxScaler((-1,1)).fit(X[tr].reshape(-1,4))
    xs=sc.transform(X.reshape(-1,4)).reshape(X.shape)
    outside=int(np.any(abs(xs[te])>1+1e-7,axis=(1,2)).sum())
    print(folder.name,len(tr),len(va),len(te),'test members outside training range:',outside,flush=True)
    if ACTION=='check': return
    folder.mkdir(exist_ok=True)
    marker=folder/'metrics.json'
    if marker.exists() and all((folder/f).exists() for f in ['model.pt','scaler.pkl','data.npz','history.csv']):
        print('Reusing completed network')
        return json.loads(marker.read_text())
    if marker.exists(): marker.unlink()
    random.seed(seed)
    torch.manual_seed(seed)
    net=RAE(34,4,NH,NL).to(DEVICE)
    opt=torch.optim.Adam(net.parameters(),lr=LR)
    loss=nn.MSELoss()
    x=torch.as_tensor(xs,dtype=torch.float32,device=DEVICE)
    gen=np.random.default_rng(SEED)
    best=float('inf')
    with (folder/'history.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['epoch','training_mse','validation_mse'])
        for epoch in range(1,epochs+1):
            net.train()
            total=torch.zeros((),device=DEVICE)
            order=gen.permutation(tr)
            for i in range(0,len(order),BATCH):
                xb=x[order[i:i+BATCH]]
                opt.zero_grad(set_to_none=True)
                l=loss(net(xb),xb)
                l.backward()
                opt.step()
                total+=l.detach()*len(xb)
            net.eval()
            with torch.no_grad():
                v=loss(net(x[va]),x[va]).item()
            train=total.item()/len(tr)
            if not np.isfinite(v+train): raise ValueError('Nonfinite loss')
            writer.writerow([epoch,train,v])
            if v<best:
                best,ep=v,epoch
                state={k:a.detach().clone() for k,a in net.state_dict().items()}
            if epoch==1 or epoch%250==0:
                print(f'  epoch {epoch}: validation {v:.5g}, best {best:.5g} at {ep}',flush=True)
                f.flush()
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        z=net.encode(x)
        dec=net.decode(z).cpu().numpy().astype(float)
        z=z.cpu().numpy()
    recon=np.maximum(sc.inverse_transform(dec.reshape(-1,4)).reshape(X.shape),0.)
    residual=X[te]-recon[te]
    if not np.isfinite(recon).all() or not np.isfinite(z).all(): raise ValueError('Nonfinite output')
    # R: held-out residuals, well-major, then history time. No observation noise.
    R=residual[:,hist,:].transpose(0,2,1).reshape(len(te),-1)
    crec=R.T@R/len(te)
    torch.save(dict(state_dict={k:a.cpu() for k,a in state.items()},best_epoch=ep,
                    n_t=34,n_q=4,n_h=NH,n_l=NL,seed=seed),folder/'model.pt')
    with (folder/'scaler.pkl').open('wb') as f: pickle.dump(sc,f)
    np.savez_compressed(folder/'data.npz',train=tr,val=va,test=te,realization=ids,concept=group,
        names=names,days=days,hist=hist,latent=z,decoded=recon,residuals=residual,
        test_realization=ids[te],C_rec_history=crec,scale=sc.scale_,offset=sc.min_)
    metrics=dict(network=folder.name,n_train=len(tr),n_val=len(va),n_test=len(te),
                 best_epoch=ep,best_val_mse=best,test_outside=outside,
                 test_rmse=float(np.sqrt(np.mean(residual**2))),
                 bias_true_minus_decoded=float(residual.mean()))
    for j,name in enumerate(names):
        metrics['rmse_'+str(name).split(':')[1]]=float(np.sqrt(np.mean(residual[:,:,j]**2)))
    marker.write_text(json.dumps(metrics,indent=2))
    return metrics


def main():
    if MODE not in ('both','separate','pooled') or ACTION not in ('check','smoke','train'):
        raise ValueError('Check MODE and ACTION')
    if ACTION != 'check':
        if torch is None: raise ImportError("Install PyTorch to run smoke or train")
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.use_deterministic_algorithms(True)
        if DEVICE=='cpu': torch.set_num_threads(1)
    with np.load(MASTER,allow_pickle=False) as f:
        X,g,ids,names,days,hist=[f[k] for k in ('prior','prior_concept','prior_realization','names','days','hist')]
    if (X.shape!=(950,34,8) or not np.isfinite(X).all() or X.min()<0 or
        len(np.unique(ids))!=950 or not np.array_equal(ids//100+1,g) or
        not np.array_equal(np.unique(g),np.arange(1,11)) or
        names.tolist()!=[f'{v}:A{i}' for v in ('WOPR','WWPR') for i in range(1,5)] or
        hist.dtype!=bool or not np.array_equal(hist,days<=1124) or hist.sum()!=17 or
        len(days)!=34 or not np.all(np.diff(days)>0)): raise ValueError('Invalid master')
    split=np.full(950,-1)
    for k in range(1,11):
        rows=np.flatnonzero(g==k)
        if len(rows)!=95: raise ValueError('Prior size')
        idx=np.random.default_rng([SEED,k]).permutation(rows)
        split[idx[:76]]=0; split[idx[76:86]]=1; split[idx[86:]]=2
    epochs=1 if ACTION=='smoke' else EPOCHS
    out=HERE/f'rae34_{RUN}_{MODE}_{ACTION}'
    print(DEVICE,out)
    if ACTION!='check':
        out.mkdir(parents=True,exist_ok=True)
        config=dict(master_sha256=hashlib.sha256(MASTER.read_bytes()).hexdigest(),epochs=epochs,
                    mode=MODE,seed=SEED,lr=LR,batch=BATCH,n_h=NH,n_l=NL,device=DEVICE,
                    torch=str(torch.__version__),numpy=np.__version__,protocol=1)
        path=out/'config.json'
        if path.exists() and json.loads(path.read_text())!=config:
            raise ValueError('Configuration changed; use a new RUN')
        path.write_text(json.dumps(config,indent=2))
        (out/'COMPLETE').unlink(missing_ok=True)
    metrics=[]
    groups=(list(range(1,11)) if MODE!='pooled' else [])+([0] if MODE!='separate' else [])
    for k in groups:
        rows=np.flatnonzero(g==k) if k else np.arange(len(g))
        for p,ph in enumerate(['oil','water']):
            cols=slice(4*p,4*p+4)
            tag=ph+('_M'+str(k) if k else '_ALL')
            result=fit(out/tag,X[rows, :,cols],ids[rows],g[rows],split[rows],names[cols],days,hist,SEED+2*k+p,epochs)
            if result:
                metrics.append(result)
                with (out/'summary.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(result))
                    w.writeheader(); w.writerows(metrics)
    if ACTION!='check':
        (out/'COMPLETE').write_text(f'{ACTION}: {len(metrics)} networks, {epochs} epochs each')
    print(ACTION,'complete',flush=True)


if __name__=='__main__':
    main()
