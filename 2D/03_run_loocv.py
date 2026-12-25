"""Grouped leave-one-time-out evaluation for the compact 188-rate dataset."""
import argparse
import importlib.util
import json
import numpy as np
from scipy.special import logsumexp, ndtr
from scipy.optimize import minimize
from config import ROOT, DATA, OUTPUT, RUN, STEPS, DAYS, PHASES, CONCEPTS
from prepare_inputs import load_rates, load_observations

# Spyder settings. Smoke tests two dates and never ranks concepts.
LOO_ACTION = "smoke"  # check, smoke, run
RAE_RUN = RUN
LOO_RUN = "v01"
SEEDS = (2026, 42, 1000, 100, 10)
B, BLOCK, BOOT_SEED = 10000, 3, 0
M = len(STEPS)

spec = importlib.util.spec_from_file_location("dsi_2d", ROOT / "02_run_dsi.py")
dsi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dsi)
ALPHA, hist = dsi.ALPHA, dsi.history
require, write_csv = dsi.ra.require, dsi.ra.write_csv


def block(i):
    return np.arange(5) * M + i


def inputs():
    # Sparse input is mapped to the decoder's well-major coordinate system.
    # Missing entries are never passed to either the update or the score.
    records = load_observations()
    y = np.full((2, 5*M), np.nan)
    sd = np.full_like(y, np.nan)
    for p in range(2):
        idx, values, errors = dsi.selection(records, p)
        y[p, idx], sd[p, idx] = values, errors
    use = np.isfinite(y)
    folds=[]
    for i in range(M):
        parts=[partition(u,i) for u in use]
        for train,test in parts:
            require(not np.intersect1d(train,block(i)).size and np.isin(test,block(i)).all(),'Fold leakage')
        (a,b),(c,d)=parts
        folds.append(dict(fold=i+1,day=int(DAYS[STEPS[i]]),oil_train=len(a),oil_test=len(b),
                          water_train=len(c),water_test=len(d),total_test=len(b)+len(d)))
    for u in use:
        require(np.array_equal(np.sort(np.concatenate([partition(u,i)[1] for i in range(M)])),
                               np.flatnonzero(u)),'Each selected observation must be tested once')
    require([r['water_test'] for r in folds]==[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5],'Wrong water dates')
    print('27 folds; 135 oil + 53 water. First 8 folds oil only. Water per well:',use[1].reshape(5,M).sum(1))
    return np.where(use,y,np.nan),np.where(use,sd,np.nan),use,folds

def fit_fold(z0,d0,decode,train_y,train_C,mk,seed,p,i):
    # The held-out observations are never passed to this function.
    z=z0.copy(); d=d0; n=len(z)
    rng=np.random.default_rng([seed,p,i])
    L=np.linalg.cholesky(train_C)
    for alpha in ALPHA:
        h=hist(d)[mk]
        H=(h-h.mean(1,keepdims=True))/np.sqrt(n-1)
        Z=(z-z.mean(0))/np.sqrt(n-1)
        A=H@H.T+alpha*train_C
        gain=np.linalg.solve((A+A.T)*.5,H@Z).T
        e=L@rng.standard_normal((len(mk),n))
        z+=(gain@(train_y[:,None]+np.sqrt(alpha)*e-h)).T
        d=decode(z)
    require(np.isfinite(d).all(),'Nonfinite posterior')
    return d[:,STEPS[i],:]

def evaluate(y,mu,C):
    # Equal-weight multivariate mixture within phase. Marginal predictive
    # quantiles by deterministic inversion, not the raw decoded P5/P95.
    L=np.linalg.cholesky(C)
    r=np.linalg.solve(L,(y[None,:]-mu).T)
    lp=-.5*(len(y)*np.log(2*np.pi)+2*np.log(L.diagonal()).sum()+(r*r).sum(0))
    score=logsumexp(lp)-np.log(len(mu))
    s=np.sqrt(np.diag(C))
    def quant(q):
        a=mu.min(0)-9*s; b=mu.max(0)+9*s
        for _ in range(46):
            mid=(a+b)/2
            left=ndtr((mid-mu)/s).mean(0)<q
            a=np.where(left,mid,a); b=np.where(left,b,mid)
        return (a+b)/2
    lo,hi=quant(.05),quant(.95)
    return score,lo,hi,s


def partition(use,i):
    selected=np.flatnonzero(use)
    return selected[selected%M!=i],selected[selected%M==i]

def run_one(seed,obs,sd,use,nets):
    shape=(2,M,4)
    scores=np.zeros(shape)
    bounds=np.full(shape+(3,5),np.nan)
    post=np.full(shape+(1000,5),np.nan,dtype=np.float32)
    ct=np.full(shape+(5,5),np.nan)
    for p,ph in enumerate(PHASES):
        for j,c in enumerate(CONCEPTS):
            z0,d0,decode,cr=nets[p,j]
            C=cr+np.diag(np.where(use[p],sd[p]**2,0.))
            for i in range(M):
                mk,b=partition(use[p],i)
                if not len(b):continue  # no water density factor; NOT a coverage success
                mu=fit_fold(z0,d0,decode,obs[p,mk],C[np.ix_(mk,mk)],mk,seed,p,i)
                wells=b//M
                test_C=C[np.ix_(b,b)]
                score,lo,hi,s=evaluate(obs[p,b],mu[:,wells],test_C)
                post[p,i,j]=mu
                scores[p,i,j]=score
                ct[p,i,j][np.ix_(wells,wells)]=test_C
                bounds[p,i,j][:,wells]=np.stack([lo,hi,s])
            print(seed,ph,c,'done',flush=True)
    y=obs.reshape(2,5,M).transpose(0,2,1)
    lo,hi,s=(bounds[:,:,:,i,:] for i in range(3))
    valid=np.isfinite(y[:,:,None,:])
    require(np.isfinite(scores).all() and np.all(np.isfinite(hi-lo)==valid)
            and np.all((hi>lo)==valid),'Check score or prediction mask')
    cov=np.where(valid,(lo<=y[:,:,None,:])&(y[:,:,None,:]<=hi),np.nan)
    return dict(lpd=scores,mu=post,heldout_y=y,error_cov=ct,lo=lo,hi=hi,cov=cov,
                wid=(hi-lo)/s,physical_width=hi-lo,days=DAYS[STEPS],concepts=CONCEPTS,phases=PHASES,seed=seed)

# %% 3. Stacking and paired circular block bootstrap
def stack_many(logp,counts):
    """Optimize over a simplex, including boundary solutions. Validate directional gap."""
    require(np.isfinite(logp).all(),'Invalid log densities')
    q=np.exp(logp-logp.max(1,keepdims=True))
    counts=np.atleast_2d(counts).astype(float)
    counts/=counts.sum(1,keepdims=True)
    w=np.full((len(counts),q.shape[1]),1/q.shape[1])
    pending=np.arange(len(w))
    for _ in range(300):
        if not len(pending):break
        x=w[pending]
        grad=(counts[pending]/np.maximum(x@q.T,1e-300))@q
        w[pending]=x*grad
        w[pending]/=w[pending].sum(1,keepdims=True)
        pending=pending[grad.max(1)>1+1e-8]
    for i in pending:
        keep=counts[i]>0
        f=q[keep]; k=counts[i,keep]
        def obj(x):
            a=np.maximum(f@x,1e-200)
            return -(k@np.log(a)),-(k/a)@f
        fit=minimize(obj,w[i],jac=True,method='SLSQP',bounds=[(0.,1.)]*len(w[i]),
                     constraints={'type':'eq','fun':lambda x:x.sum()-1,'jac':lambda x:np.ones_like(x)},
                     options={'maxiter':1000,'ftol':1e-13})
        w[i]=np.maximum(fit.x,0)
        w[i]/=w[i].sum()
    gap=((counts/np.maximum(w@q.T,1e-300))@q).max(1)-1
    require(np.isfinite(w).all() and np.allclose(w.sum(1),1) and gap.max()<1e-5,'Stacking did not converge')
    return w

def summarize(root,results,fold_info):
    # results = (S,2,27,4), (S,2,27,4,5), (S,2,27,4,5)
    phase,cov,wid=[np.stack(v) for v in zip(*results)]
    l=phase.sum(1); e=l.sum(1); w=np.stack([stack_many(v,np.ones(M))[0] for v in l])
    ref=int(e.mean(0).argmax())  # fixed across seeds and bootstrap replicates
    rng=np.random.default_rng(BOOT_SEED)
    starts=rng.integers(0,M,size=(B,(M+BLOCK-1)//BLOCK))
    ix=((starts[:,:,None]+np.arange(BLOCK))%M).reshape(B,-1)[:,:M]
    freq=np.array([np.bincount(row,minlength=M) for row in ix])
    bw=np.concatenate([stack_many(l[0],freq[i:i+256]) for i in range(0,B,256)])
    be=freq@l[0]
    bd=be-be[:,[ref]]
    np.savez(root/'summary.npz',lpd=l,phase_lpd=phase,elpd=e,weights=w,concepts=CONCEPTS,seeds=SEEDS,
             cover=cov,width=wid,boot_first_seed=SEEDS[0],boot_indices=ix,boot_w=bw,boot_delta=bd,ref=CONCEPTS[ref])
    rows=[]; cal=[]; folds=[]
    for j,c in enumerate(CONCEPTS):
        diff=l[:,:,j]-l[:,:,ref]
        ci=np.percentile(bw[:,j],[2.5,97.5]); di=np.percentile(bd[:,j],[2.5,97.5])
        row=dict(concept=c,reference=CONCEPTS[ref],elpd=e[:,j].mean(),seed_sd=e[:,j].std(ddof=1),
                 mean_fold_sd=l[:,:,j].std(1,ddof=1).mean(),delta=diff.sum(1).mean(),
                 mean_descriptive_paired_se=np.sqrt(M)*diff.std(1,ddof=1).mean(),
                 weight=w[:,j].mean(),weight_seed_sd=w[:,j].std(ddof=1),
                 first_seed=SEEDS[0],first_weight=w[0,j],first_w_low=ci[0],first_w_high=ci[1],
                 first_delta=diff[0].sum(),first_d_low=di[0],first_d_high=di[1],
                 coverage=np.nanmean(cov[:,:,:,j]),median_width_error_sd=np.nanmedian(wid[:,:,:,j]))
        rows.append(row)
        print(c,'ELPD',round(row['elpd'],2),'weight',round(row['weight'],4),'coverage',round(row['coverage'],3))
        for k,seed in enumerate(SEEDS):
            for p,ph in enumerate(PHASES):
                cal.append(dict(seed=seed,concept=c,phase=ph,coverage=np.nanmean(cov[k,p,:,j]),
                                median_width_error_sd=np.nanmedian(wid[k,p,:,j]),elpd=phase[k,p,:,j].sum()))
            for i in range(M):
                folds.append(dict(seed=seed,concept=c,**fold_info[i],oil=phase[k,0,i,j],
                                  water=phase[k,1,i,j],combined=l[k,i,j]))
    write_csv(root/'summary.csv',rows);write_csv(root/'phase_by_seed.csv',cal)
    write_csv(root/'fold_scores.csv',folds)
    print('Best by seed:',[CONCEPTS[j] for j in e.argmax(1)],'fixed reference:',CONCEPTS[ref])



def smoke(out, obs, sd, use, nets):
    rows = []
    for i in (0, M-1):
        for p, phase in enumerate(PHASES):
            mk, b = partition(use[p], i)
            if not len(b):
                continue
            z, d, decode, cr = nets[p, 0]
            C = cr + np.diag(np.where(use[p], sd[p]**2, 0.0))
            mu = fit_fold(z, d, decode, obs[p, mk], C[np.ix_(mk, mk)], mk, SEEDS[0], p, i)
            score, lo, hi, sigma = evaluate(obs[p, b], mu[:, b//M], C[np.ix_(b, b)])
            require(np.isfinite(score) and np.isfinite([lo, hi, sigma]).all()
                    and (hi > lo).all(), "Invalid predictive distribution")
            row = dict(day=int(DAYS[STEPS[i]]), phase=phase, train=len(mk),
                       held_out=len(b), log_score=float(score))
            print(row)
            rows.append(row)
    require(len(rows) == 3, "Expected three scored phase blocks")
    write_csv(out / "smoke_only.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=["check", "smoke", "run"], default=LOO_ACTION)
    parser.add_argument("--rae-run", default=RAE_RUN)
    parser.add_argument("--run", default=LOO_RUN)
    args = parser.parse_args()
    require(args.action in ("check", "smoke", "run"), "Invalid LOO_ACTION")
    for name in (args.rae_run, args.run):
        require(name and all(ch.isalnum() or ch in "-_" for ch in name), "Invalid run ID")
    require(min(ALPHA) > 0 and np.isclose(sum(1/a for a in ALPHA), 1.), "Invalid alpha")
    obs, sd, use, folds = inputs()
    if args.action == "check":
        print("All 188 observations held out exactly once. No networks loaded.")
        return
    pilot = args.action == "smoke"
    action = "smoke" if pilot else "train"
    folder = OUTPUT / f"separate_{action}_{args.rae_run}"
    marker = folder / "COMPLETE"
    require(marker.is_file() and marker.read_text().strip() == action,
            f"Missing completed separate {action} training: {folder}")
    out = ROOT / "generated" / "loocv" / f"{args.action}_{args.run}"
    if out.exists():
        raise FileExistsError(f"{out} exists. Change LOO_RUN or --run.")
    import torch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, "| Networks:", folder)
    concepts = CONCEPTS[:1] if pilot else CONCEPTS
    nets = {}
    for j, c in enumerate(concepts):
        x = load_rates("prior_" + c)
        for p, phase in enumerate(PHASES):
            nets[p, j] = dsi.load_network(folder, c, phase, x[:, :, 5*p:5*p+5], action, device)
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "fold_design.csv", folds)
    if pilot:
        print("SMOKE ONLY: concept 0, first and last dates. No scientific ranking.")
        smoke(out, obs, sd, use, nets)
    else:
        results = []
        for seed in SEEDS:
            result = run_one(seed, obs, sd, use, nets)
            np.savez(out / f"seed_{seed}.npz", **result)
            results.append(tuple(result[k] for k in ("lpd", "cov", "wid")))
        summarize(out, results, folds)
    meta = dict(action=args.action, networks=folder.name, concepts=concepts,
                seeds=SEEDS[:1] if pilot else SEEDS, alpha=ALPHA,
                evaluated_folds=[1, M] if pilot else list(range(1, M+1)),
                bootstrap_replicates=0 if pilot else B, block=BLOCK, bootstrap_seed=BOOT_SEED,
                torch=str(torch.__version__), device=str(device), numpy=np.__version__,
                obs_sha256=dsi.ra.sha(DATA / "observations_2d.npz"))
    (out / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "COMPLETE").write_text(args.action, encoding="utf-8")
    print("LOO-CV COMPLETE:", out)


if __name__ == "__main__":
    main()
