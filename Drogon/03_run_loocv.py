"""Drogon grouped LOO-CV. Requires NumPy, PyTorch and SciPy (ndtri_exp).
Run prepare_inputs.py and 01_train_rae.py first. Keep 02_run_dsi.py alongside
this script for its network loader; full-history DSI outputs are not used.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import csv
import hashlib
import json
import runpy
import time
from datetime import datetime
from pathlib import Path
import numpy as np
from drogon_config import MASTER, GENERATED, SEEDS

ACTION = "smoke"  # smoke or full
MODE = "both"     # match 01_train_rae.py: both or separate
RUN = "v01"
seeds = list(SEEDS)
alpha = (12.,6.,4.,2.)
A = np.ones((17,8), dtype=bool)


def setup():
    global M, structural, networks, inputs
    import torch
    if ACTION not in ("smoke","full") or MODE not in ("both","separate"):
        raise ValueError("Check ACTION and MODE")
    stage = "smoke" if ACTION=="smoke" else "train"
    src = GENERATED/"rae"/f"rae34_{RUN}_{MODE}_{stage}"
    if not (src/"COMPLETE").is_file():
        raise FileNotFoundError(f"Missing completed RAE run: {src}")
    cfg = json.loads((src/"config.json").read_text())
    if (cfg["master_sha256"]!=hashlib.sha256(MASTER.read_bytes()).hexdigest()
            or cfg["epochs"]!=(1 if stage=="smoke" else 5000) or cfg["mode"]!=MODE):
        raise ValueError("RAE input or training mode mismatch")
    with np.load(MASTER) as f:
        M = dict(f)
    structural = ~M["history_any_nonzero_prior"]
    # Recreate observations from the input simulations, never from DSI outputs.
    runpy.run_path(str(Path(__file__).with_name("prepare_inputs.py")))["main"]()
    with np.load(GENERATED/"loo_observations.npz") as f:
        inputs = dict(f)
    if not (np.array_equal(inputs["seeds"],seeds) and
            np.array_equal(inputs["realization"],M["truth_realization"]) and
            inputs["obs"].shape==inputs["sd"].shape==(5,50,2,68)):
        raise ValueError("Check LOO inputs")
    dsi = runpy.run_path(str(Path(__file__).with_name("02_run_dsi.py")))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    print("Device:",device,"| 17 folds, 128 conditioning + 8 held out per fold")
    networks = [[],[]]
    for p,phase in enumerate(("oil","water")):
        sl = slice(4*p,4*p+4)
        for k in range(1,11):
            folder = src/f"{phase}_M{k}"
            with np.load(folder/"data.npz") as f:
                data = dict(f)
            decode = dsi["load_decoder"](folder,data,device)
            sel = M["prior_concept"]==k
            dsi["audit"](data,M["prior"][sel,:,sl],M["prior_realization"][sel],
                         k,M["names"][sl],M,decode)
            networks[p].append((data,decode))


from scipy.special import logsumexp
# For reported Y=max(0,X), use density on positive entries and conditional
# orthant mass on reported zeros, then average over ensemble members.
from scipy.special import log_ndtr,ndtri_exp
gx,gw=np.polynomial.legendre.leggauss(96)
from scipy.stats import qmc
# Fixed common Sobol points for 3 or 4 simultaneous censored components.
U=np.log(qmc.Sobol(d=3,scramble=True,seed=2026).random_base2(9))
def logmass(mean,S):
    L=np.linalg.cholesky(S)
    xs=[]; total=0.
    for i in range(len(L)):
        v=-mean[:,i,None]
        for j in range(i):v=v-L[i,j]*xs[j]
        a=log_ndtr(v/L[i,i])
        total=total+a
        if i+1<len(L):xs.append(ndtri_exp(a+U[:,i]))
    return logsumexp(total,axis=1)-np.log(len(U))
def censored(y,mu,C):
    pos=y>0;z=~pos
    B=C[np.ix_(pos,pos)];D=C[np.ix_(z,pos)]
    a=np.zeros(len(mu));mean=mu[:,z];S=C[np.ix_(z,z)]
    if pos.any():
        L=np.linalg.cholesky(B);r=np.linalg.solve(L,(y[pos]-mu[:,pos]).T)
        a=-.5*(r*r).sum(0)-np.log(np.diag(L)).sum()-.5*pos.sum()*np.log(2*np.pi)
        F=np.linalg.solve(L,D.T)
        mean=mean+r.T@F;S=S-F.T@F
    drop=logsumexp(a)-np.log(len(mu))
    sig=np.sqrt(S.diagonal());h=-mean/sig
    if z.sum()==1: mass=log_ndtr(h[:,0])
    elif z.sum()==2:
        rho=S[0,1]/sig.prod()
        first,second=np.sort(h,axis=1).T
        l=log_ndtr(first)
        x=ndtri_exp(l[:,None]+np.log((gx+1)/2))
        mass=l+logsumexp(log_ndtr((second[:,None]-rho*x)/np.sqrt(1-rho**2))+np.log(gw/2),axis=1)
    else: mass=logmass(mean,S)
    return logsumexp(a+mass)-np.log(len(mu)),drop


def run(task):
    seed,c,p=task
    y=inputs["obs"][seeds.index(seed),c,p]
    sd=inputs["sd"][seeds.index(seed),c,p]
    # Well-major, then time. All reported zeros are retained.
    t,j=np.where(A[:,:4].T)
    folds=np.unique(j);assert len(folds)==17 and len(y)==68 and np.all(sd>0)
    noise=[np.random.default_rng([seed,c,p,int(i)]).standard_normal((4,95,len(y))) for i in folds]
    pred=[np.random.default_rng([seed,c,p,int(i),7]).standard_normal((95,4)) for i in folds]
    lp=np.zeros((10,17));cov=np.zeros((10,len(y)));wid=cov.copy();drop=lp.copy();gaussian=lp.copy()
    for k,(data,decode) in enumerate(networks[p]):
        CD=data['C_rec_history']+np.diag(sd**2)
        z=np.repeat(data['latent'][None].astype(float),17,0)
        h=np.repeat(data['decoded'][:,j,t].reshape(1,95,-1),17,0)
        masks=[np.where(j!=i)[0] for i in folds]
        assert all(len(m)==64 for m in masks)
        Cs=[CD[np.ix_(m,m)] for m in masks]
        Ls=[np.linalg.cholesky(C) for C in Cs]
        for a,v in enumerate(alpha):
            for f,m in enumerate(masks):
                D=h[f][:,m]; ad=D-D.mean(0);az=z[f]-z[f].mean(0)
                G=np.linalg.solve(ad.T@ad/94+v*Cs[f]+1e-8*np.eye(len(m)),ad.T@az/94)
                z[f]+=(y[m]+np.sqrt(v)*(noise[f][a][:,m]@Ls[f].T)-D)@G
            h=decode(z.reshape(-1,64))[:,j,t].reshape(17,95,-1)
        for f,i in enumerate(folds):
            b=j==i;C=CD[np.ix_(b,b)];L=np.linalg.cholesky(C)
            mu=h[f][:,b];r=np.linalg.solve(L,(y[b]-mu).T)
            lp[k,f]=logsumexp(-.5*(r*r).sum(0))-np.log(95)-np.log(np.diag(L)).sum()-.5*b.sum()*np.log(2*np.pi)
            gaussian[k,f]=drop[k,f]=lp[k,f]
            if (y[b]==0).any():lp[k,f],drop[k,f]=censored(y[b],mu,C)
            lo,hi=np.percentile(np.maximum(0,mu+pred[f][:,t[b]]@L.T),[5,95],axis=0)
            cov[k,b]=(lo<=y[b])&(y[b]<=hi);wid[k,b]=(hi-lo)/np.sqrt(C.diagonal())
    return lp,cov,wid,y,sd,drop,gaussian


def summarize(out):
    def report(*args):
        print(*args)
        with (out/'summary.txt').open('a') as h:print(*args,file=h)
    def save(name,header,rows):
        with (out/name).open('w',newline='') as file:
            w=csv.writer(file);w.writerow(header);w.writerows(rows)
    F=[dict(np.load(out/f'scored34_{s}.npz')) for s in seeds]
    owner=M['truth_concept'];idx=np.arange(50)
    rng=np.random.default_rng(0)
    perm=np.stack([rng.permutation(owner) for _ in range(10000)])
    boot=rng.integers(50,size=(10000,50))
    def describe(winners):
        hits=winners==owner
        null=(perm[:,None,:]==winners).sum((1,2))
        report('hits',hits.sum(1),hits.mean(),'one-sided p',(1+(null>=hits.sum()).sum())/10001,'95% truth bootstrap',np.percentile(hits.mean(0)[boot].mean(1),[2.5,97.5]))
        return hits
    for key in ['gaussian','drop','lp']:
        report(key)
        scores=np.stack([f[key].sum(1) for f in F])
        E=scores.sum(-1);best=E.argmax(2)+1
        assert np.isfinite(E).all()
        hits=describe(best)
    report('hit histogram 0-5',np.bincount(hits.sum(0),minlength=6))
    report('mean ELPD winner hits',sum(E.mean(0).argmax(1)+1==owner))
    report('R51',best[:,M['truth_realization']==51].ravel())
    report('selected',np.bincount(best.ravel(),minlength=11)[1:])
    report('correct',np.bincount(best[hits],minlength=11)[1:])
    # EM stacking in parallel, check optimality by feasible directional derivatives
    P=np.exp(scores-scores.max(2,keepdims=True))
    W=np.full(E.shape,.1)
    for it in range(50000):
        grad=(P/(P*W[...,None]).sum(2,keepdims=True)).mean(-1)
        if grad.max()-1<1e-6:break
        W*=grad
    report('stacking optimality gap per fold',grad.max()-1)
    own=W[:,idx,owner-1]
    report('mean own weight',own.mean(),'interval',np.percentile(own.mean(0)[boot].mean(1),[2.5,97.5]))
    for key in ['cov','wid']:
        q=np.stack([f[key] for f in F]).transpose(0,1,3,2,4)
        fn=np.mean if key=='cov' else np.median
        for tag,v in [('own',q[:,idx,owner-1]),('all',q)]:
            report(key,tag,fn(v),[fn(v[...,p,:]) for p in range(2)])
    save('Drogon_truths.csv',['truth_id','realization','generating_model']+[f'winner_{s}' for s in seeds]+['correct_out_of_5','winner_mean_ELPD','mean_generating_weight'],([M['truth_id'][c],M['truth_realization'][c],owner[c],*best[:,c],hits[:,c].sum(),E[:,c].mean(0).argmax()+1,own[:,c].mean()] for c in idx))
    save('Drogon_scores.csv',['seed','truth_id','realization','generating_model','model','ELPD','weight','coverage','median_width_error_SD','delta_vs_winner','descriptive_paired_SE'],([s,M['truth_id'][c],M['truth_realization'][c],owner[c],k+1,E[i,c,k],W[i,c,k],F[i]['cov'][c,:,k].mean(),np.median(F[i]['wid'][c,:,k]),E[i,c,k]-E[i,c].max(),np.sqrt(17)*np.std(scores[i,c,k]-scores[i,c,best[i,c]-1],ddof=1)] for i,s in enumerate(seeds) for c in idx for k in range(10)))
    np.savez_compressed(out/'Drogon_predictions.npz',seeds=seeds,truth_id=M['truth_id'],owner=owner,realization=M['truth_realization'],days=M['days'][:17],active=A,structural_zero=structural,alpha=alpha,names=M['names'],weights=W,**{key:np.stack([f[key] for f in F]) for key in F[0]})

    report("Main score: lp (censored Gaussian mixture); structural zeros retained as reported zeros.")
    report("17 folds; 136 scored observations per truth and seed; 128 conditioned per fold.")


def main():
    setup()
    if ACTION=="smoke":
        print("SMOKE ONLY: one history, one seed, all concepts. No scientific ranking.")
        for p,phase in enumerate(("oil","water")):
            result = run((seeds[0],0,p))
            if result[0].shape!=(10,17) or not all(np.isfinite(v).all() for v in result):
                raise ValueError("Invalid LOO results: "+phase)
            print(phase, "OK: 10 concepts, 17 folds, 68 held-out rates")
        print("LOO-CV SMOKE PASSED")
        return
    out = GENERATED/"loocv"/(f"full_{MODE}_{RUN}_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True)
    start=time.time()
    for s in seeds:
     rows=[]
     for c in range(50):
      for p in range(2):rows.append(run((s,c,p)))
      if c%5==4:print(f'Seed {s}, truth {c+1}/50, {time.time()-start:.0f}s',flush=True)
     np.savez_compressed(out/f'scored34_{s}.npz',**{key:np.stack(x).reshape(50,2,*x[0].shape) for key,x in zip(['lp','cov','wid','obs','sd','drop','gaussian'],zip(*rows))})

    summarize(out)
    (out/"COMPLETE").write_text("50 histories, 5 seeds, 17 folds, 10 concepts")
    print("LOO-CV COMPLETE:",out)


if __name__=="__main__":
    main()
