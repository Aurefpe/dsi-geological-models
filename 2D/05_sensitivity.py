"""One-factor sensitivity analysis of 2D prior separability, not LOO-CV."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed, parallel_config
from config import ROOT, OUTPUT, RUN, PHASES
from prepare_inputs import load_rates

# Spyder defaults. Smoke does not need full training or a previous WS run.
SENS_ACTION = "smoke"  # check, smoke, run
RAE_RUN = RUN
REFERENCE = None  # optional path to a completed 04_run_wasserstein result directory
WORKERS = 2
CASES = [(64,1000,30), (64,1000,43), (64,95,55), (64,500,55),
         (16,1000,55), (128,1000,55)]  # latent dimension, members per concept, times
HERE = ROOT


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


w = module("wasserstein_2d", "04_run_wasserstein.py")
C = w.C
require, sha, write_csv = w.ra.require, w.ra.sha, w.ra.write_csv


def trainer():
    # A fresh module for every case keeps 01_train_rae defaults unchanged.
    return module("isolated_rae", "01_train_rae.py")


def reference(pool, chosen):
    candidates = [Path(chosen)] if chosen else list((ROOT/"generated"/"wasserstein").glob("*"))
    good = []
    for d in candidates:
        if not all((d/k).is_file() for k in ("protocol.json","mean_D.csv","pairs.csv","COMPLETE")):
            continue
        cfg = json.loads((d/"protocol.json").read_text(encoding="utf-8"))
        checks = {k:v for k,v in cfg["files"].items() if k.startswith("ALL_")}
        if (cfg["permutations"] == w.B and cfg["seed"] == w.SEED and checks
                and cfg["training_module"] == sha(w.ra.__file__)
                and cfg["source"] == sha(w.__file__)
                and all(sha(pool/"Pooled"/k) == v for k,v in checks.items())):
            good.append((d,cfg))
    require(len(good)==1, "Need one matching completed 04 run. Set REFERENCE if multiple runs exist.")
    d,cfg = good[0]
    with (d/"pairs.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    print("Reference:", d)
    return d,cfg,rows


def subset(n):
    # Same fixed random ordering and nested subsets as in the original study.
    # Local member_id in each split is mapped to the original ID by member_map.npz.
    return np.stack([np.sort(np.random.default_rng(2026+j).permutation(1000)[:n]) for j in range(4)])

def experiment(root,p,spec,x,hashes,action,workers):
    l,n,t=spec
    name=f'{p}_nl{l}_N{n}_t{t-1}'
    folder=root/name
    r=trainer()
    r.N, r.LATENT, r.DAYS = n, l, r.DAYS[:t]
    # Match floor(0.8*n) and floor(0.9*n), including the n=95 split.
    r.TRAIN_SIZE = int(.8*n)
    r.VALIDATION_SIZE = int(.9*n) - r.TRAIN_SIZE
    require(max(r.STEPS) < t, 'Window shorter than the history')
    
    ids=subset(n)
    data=x[(ids+1000*np.arange(4)[:,None]).ravel(),:t,:].copy()
    base=str(folder/'Pooled'/r.tag('ALL',p))
    print(name,data.shape,flush=True)
    if action=='check':
        sc,_,_=r.normalize(data,r.split(list(C),42))
        require(sc.n_samples_seen_==4*int(.8*n)*t,'Scaler')
        return
    folder.mkdir(parents=True,exist_ok=True)
    marker=folder/'TRAINED.json'
    keys=['latent.npy','reconstructed_original.npy','split.npz','scaler.pkl','final.pt','manifest.json']
    if not marker.exists():
        np.savez(folder/'member_map.npz',concepts=C,original_member_id=ids,local_member_id=np.arange(n),days=r.DAYS)
        r.fit_one(folder,'ALL',p,list(C),data,hashes,'smoke' if action=='smoke' else 'train','pooled')
        marker.write_text(json.dumps({k:sha(base+'_'+k) for k in keys}))
    else:
        require(json.loads(marker.read_text())=={k:sha(base+'_'+k) for k in keys},'Modified artifacts: '+name)
    z=np.load(base+'_latent.npy').astype(float)
    rec=np.load(base+'_reconstructed_original.npy',mmap_mode='r')
    with np.load(base+'_split.npz') as f:
        te=f['test']
        require(np.array_equal(te,r.split(list(C),42)[2]),'Test mismatch')
    require(z.shape==(4*n,l) and rec.shape==data.shape and np.isfinite(z).all(),'Invalid trained model')
    err=float(np.linalg.norm(data[te]-rec[te])/np.linalg.norm(data[te]))
    vectors=dict(zip(C,np.split(z,4)))
    count=3 if action=='smoke' else 999
    with parallel_config(backend='loky',inner_max_num_threads=1):
        rows=Parallel(n_jobs=workers,verbose=5)(
            delayed(w.job)(folder,p,'pooled',k,a,b,vectors[a],vectors[b],count)
            for k,(a,b) in enumerate(w.PAIRS))
    prev=0.
    for i,row in enumerate(sorted(rows,key=lambda a:a['p'])):
        prev=max(prev,min(1.,(6-i)*row['p']));row['p_holm']=prev
    write_csv(folder/'pairs.csv',rows)
    return summarize(name,p,spec,rows,err)

def summarize(name,p,spec,rows,err):
    l,n,t=spec
    require([(a['first'],a['second']) for a in rows]==w.PAIRS,'Pair order')
    mean=float(np.mean([float(a['D']) for a in rows]))
    require(np.isfinite([mean,err]).all(), 'Invalid summary')
    print(name,'mean D',round(mean,5),'test relative RMSE (%)',round(100*err,3))
    return dict(setup=name,phase=p,latent=l,members=n,steps=t,last_index=t-1,
                mean_D=mean,test_relative_rmse=err)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", default=SENS_ACTION, choices=["check","smoke","run"])
    parser.add_argument("--rae-run", default=RAE_RUN)
    parser.add_argument("--reference", default=REFERENCE)
    parser.add_argument("--jobs", default=WORKERS, type=int)
    args = parser.parse_args()
    action = args.action
    require(action in ("check","smoke","run") and args.jobs > 0, "Invalid action or worker count")
    require(w.SEED == 2026 and w.B == 999 and w.ra.SEED == 42 and w.ra.N == 1000
            and w.ra.LATENT == 64 and len(w.ra.DAYS) == 55, "Check reference settings")
    hashes = {c: sha(w.ra.prior_path(c)) for c in C}
    x = np.concatenate([load_rates("prior_"+c) for c in C])
    require(np.min(x) >= 0, "Negative simulated prior rates")
    inputs = {p:x[:,:,5*j:5*j+5] for j,p in enumerate(PHASES)}
    for case in CASES:
        for p in PHASES:
            experiment(ROOT,p,case,inputs[p],hashes,"check",args.jobs)
    print("CHECK PASSED: 12 input, split and scaler checks.")
    if action == "check":
        return
    pilot = action == "smoke"
    cases = [(64,95,55)] if pilot else CASES
    meta = dict(cases=cases, action=action, training_seed=42, subset_seed=2026,
                permutation_seed=w.SEED, permutations=3 if pilot else w.B,
                data=hashes, source=sha(__file__), training=sha(w.ra.__file__),
                wasserstein=sha(w.__file__), config=sha(ROOT/"config.py"),
                note="Sample size affects training and distances. Windows start at report zero.")
    out = []
    if pilot:
        print("SMOKE ONLY: one epoch per phase, 95 members per concept, 3 permutations.")
    else:
        pool = OUTPUT / f"pooled_train_{args.rae_run}"
        require((pool/"COMPLETE").is_file() and (pool/"COMPLETE").read_text().strip()=="train",
                "Run full pooled training first")
        d,cfg,rows = reference(pool,args.reference)
        meta.update(reference=sha(d/"protocol.json"),pairs=sha(d/"pairs.csv"))
        for p in PHASES:
            _,_,m,err,_,_ = w.load(pool,"ALL",p,{},"train")
            require(m["data_sha256"] == hashes and np.isclose(err,cfg["pooled_test_relative_rmse"][p]),
                    "Reference mismatch")
            base = [a for a in rows if a["phase"]==p and a["view"]=="pooled"]
            out.append(summarize("reference_"+p,p,(64,1000,55),base,err))
    ident = hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:14]
    root = ROOT / "generated" / "sensitivity" / (action+"_"+ident)
    root.mkdir(parents=True,exist_ok=True)
    (root/"protocol.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(root)
    for case in cases:
        for p in PHASES:
            row = experiment(root,p,case,inputs[p],hashes,action,args.jobs)
            out.append(row)
            if not pilot:
                write_csv(root/"sensitivity.csv",out)
    (root/"COMPLETE").write_text(action,encoding="utf-8")
    print("SENSITIVITY SMOKE PASSED. Not scientific results." if pilot
          else f"SENSITIVITY COMPLETE: {root / 'sensitivity.csv'}")


if __name__ == "__main__":
    main()
