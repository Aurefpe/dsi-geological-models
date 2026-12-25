"""2D prior separability. No observations, truth or posterior inputs."""
import argparse
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from joblib import Parallel, delayed, parallel_config
from config import ROOT, OUTPUT, RUN, CONCEPTS, PHASES, DAYS, N, LATENT, HIDDEN
from prepare_inputs import load_rates

# Spyder settings. The smoke test needs only pooled_smoke_v01.
WS_ACTION = "smoke"  # check, smoke, run
RAE_RUN = RUN
SEPARATE = True      # full run: add both concept-specific encoder views
N_JOBS = 2           # reduce to 1 on memory-limited computers
B = 999
SEED = 2026
C = tuple(CONCEPTS)
PAIRS = list(itertools.combinations(C, 2))

spec = importlib.util.spec_from_file_location("rae_2d", ROOT / "01_train_rae.py")
ra = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ra)
require, sha, write_csv = ra.require, ra.sha, ra.write_csv


def load(root, c, p, hashes, action):
    base = str(root / ra.leaf(c, p) / ra.tag(c, p))

    def path(suffix):
        f = Path(base + "_" + suffix)
        hashes[f.name] = sha(f)
        return f

    groups = C if c == "ALL" else (c,)
    meta = json.loads(path("manifest.json").read_text(encoding="utf-8"))
    require(meta["phase"] == p and meta["variables"] == ra.variables(p)
            and tuple(meta["concepts"]) == groups and meta["action"] == action
            and meta["mode"] == ("pooled" if c == "ALL" else "separate")
            and meta["source"] == "npz" and meta["training_only_scaler"]
            and meta["time_days"] == DAYS.tolist() and meta["seed"] == ra.SEED
            and meta["latent"] == LATENT and meta["hidden"] == HIDDEN,
            "Incompatible network: " + base)
    x = np.load(path("data_prior_original.npy"))
    z = np.load(path("latent.npy")).astype(float)
    n = len(groups) * N
    require(x.shape == (n, len(DAYS), 5) and z.shape == (n, LATENT)
            and np.isfinite(z).all(), "Invalid prior or latent array")
    j = PHASES.index(p)
    for i, g in enumerate(groups):
        require(meta["data_sha256"][g] == sha(ra.prior_path(g)), "Changed prior: " + g)
        ref = load_rates("prior_" + g)[:, :, 5*j:5*j+5]
        np.testing.assert_array_equal(x[i*N:(i+1)*N], ref)
    split = ra.split(groups, ra.SEED)
    with np.load(path("split.npz")) as f:
        labels = f["concept_id"].astype(str)
        np.testing.assert_array_equal(labels, np.repeat(groups, N))
        np.testing.assert_array_equal(f["member_id"], np.tile(np.arange(N), len(groups)))
        for key, ids in zip(("train", "val", "test"), split):
            np.testing.assert_array_equal(f[key], ids)
    sc, _, _ = ra.normalize(x, split)
    if c != "ALL":
        return x, z, meta, sc, path("final.pt")
    rec = np.load(path("reconstructed_original.npy"), mmap_mode="r")
    te = split[2]
    require(rec.shape == x.shape and np.isfinite(rec[te]).all(), "Invalid reconstruction")
    rel = float(np.linalg.norm(x[te] - rec[te]) / np.linalg.norm(x[te]))
    raw = sc.transform(x.reshape(-1, 5)).reshape(n, -1)
    return (x, labels, meta, rel, {g: z[labels == g] for g in C},
            {g: raw[labels == g].astype(float) for g in C})


def views(p, hashes, pool_dir, sep_dir, action):
    x,lab,m,err,pool,raw=load(pool_dir,'ALL',p,hashes,action)
    data={'pooled':pool,'raw':raw}
    if sep_dir is not None:
        import torch
        device='cuda' if torch.cuda.is_available() else 'cpu'
        for c in C:
            xc,zc,mc,sc,pt=load(sep_dir,c,p,hashes,action)
            require(m['data_sha256'][c]==mc['data_sha256'][c] and np.array_equal(xc,x[lab==c]),'Prior mismatch '+p+c)
            net=ra.make_net()
            net.load_state_dict(torch.load(pt,map_location='cpu',weights_only=True))
            net.to(device).eval()
            y=sc.transform(x.reshape(-1,5)).reshape(x.shape)
            with torch.no_grad():
                zz=torch.cat([net.get_latent(b.to(device)).cpu() for b in torch.as_tensor(y,dtype=torch.float32).split(128)]).numpy().astype(float)
            require(np.isfinite(zz).all() and np.allclose(zz[lab==c],zc,rtol=.001,atol=.005),'Encoder check failed '+p+c)
            data[c]={j:zz[lab==j] for j in C}
    return data,err,m['data_sha256']

def pair(A,Bx,count,seed):
    # Permutations only reshuffle rows. Precompute all squared costs once.
    n=len(A)
    X=np.vstack((A,Bx)).astype(float)
    require(A.shape==Bx.shape and n>1,'Equal ensembles required')
    q=(X*X).sum(1)
    cost=np.maximum(q[:,None]+q[None,:]-2*(X@X.T),0)
    def value(idx):
        i,j=idx[:n],idx[n:]
        spread=X[i].var(0).sum()+X[j].var(0).sum()
        if spread<=0: raise ValueError('Zero spread')
        a=cost[np.ix_(i,j)]
        r,c=linear_sum_assignment(a)
        w=np.sqrt(a[r,c].mean())
        return w,w/np.sqrt(spread)
    w,wn=value(np.arange(2*n))
    rng=np.random.default_rng(seed)
    null=np.array([value(rng.permutation(2*n))[1] for _ in range(count)])
    return dict(W2=w,Wn=wn,W0=null.mean(),D=np.sqrt(max(wn**2-null.mean()**2,0)),
                p=(1+int((null>=wn).sum()))/(count+1),null=null)

def job(folder,phase,view,k,a,b,x,y,count):
    f=folder/f'{phase}_{view}_{a}_{b}.npz' if folder else None
    if f and f.exists():
        with np.load(f) as z:res={j:z[j] for j in z.files}
    else:
        res=pair(x,y,count,[SEED,k])
        if f:
            temp=f.with_suffix('.part.npz')
            np.savez(temp,**res)
            temp.replace(f)
    require(len(res.pop('null'))==count,'Invalid permutation count')
    return dict(phase=phase,view=view,first=a,second=b,**{key:float(val) for key,val in res.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("check", "smoke", "run"), default=WS_ACTION)
    parser.add_argument("--rae-run", default=RAE_RUN)
    parser.add_argument("--jobs", type=int, default=N_JOBS)
    parser.add_argument("--no-separate", action="store_true")
    args = parser.parse_args()
    require(args.action in ("smoke", "check", "run") and args.jobs > 0, "Invalid settings")
    require(args.rae_run and all(c.isalnum() or c in "-_" for c in args.rae_run), "Invalid run ID")
    pilot = args.action == "smoke"
    action = "smoke" if pilot else "train"
    pool_dir = OUTPUT / f"pooled_{action}_{args.rae_run}"
    separate = SEPARATE and not args.no_separate and not pilot
    sep_dir = OUTPUT / f"separate_train_{args.rae_run}" if separate else None
    for folder in [pool_dir] + ([sep_dir] if separate else []):
        marker = folder / "COMPLETE"
        require(marker.is_file() and marker.read_text().strip() == action,
                f"Missing completed {action} networks: {folder}")
    print("Networks:", pool_dir, flush=True)
    if pilot:
        print("SMOKE ONLY: pooled and scaled responses, 3 permutations. No scientific ranking.")
    hashes, errors, tasks = {}, {}, []
    for ph in PHASES:
        data, errors[ph], _ = views(ph, hashes, pool_dir, sep_dir, action)
        for view in ["pooled", "raw"] + (["first_encoder", "second_encoder"] if separate else []):
            for k, (a, b) in enumerate(PAIRS):
                key = a if view == "first_encoder" else b if view == "second_encoder" else view
                tasks.append((ph, view, k, a, b, data[key][a], data[key][b]))
    print("Inputs OK:", len(tasks), "pair tests. No observations used.", flush=True)
    if args.action == "check":
        print("Full training artifacts verified. No distances computed.")
        return
    count = 3 if pilot else B
    folder = None
    if not pilot:
        cfg = json.dumps(dict(files=hashes, source=sha(__file__), training_module=sha(ra.__file__),
                              pooled_test_relative_rmse=errors, permutations=B, seed=SEED,
                              separate=separate, numpy=np.__version__,
                              holm="Six pairs per phase and view; descriptive for label-trained encoders",
                              random_divisions="Same indices across phases and views per pair"),
                         sort_keys=True, indent=2)
        folder = ROOT / "generated" / "wasserstein" / hashlib.sha256(cfg.encode()).hexdigest()[:16]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "protocol.json").write_text(cfg, encoding="utf-8")
        print(folder)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        rows = Parallel(n_jobs=args.jobs, verbose=5)(delayed(job)(folder, *t, count) for t in tasks)
    require(all(np.isfinite([r[k] for k in ("W2", "Wn", "W0", "D", "p")]).all()
                for r in rows), "Invalid Wasserstein statistics")
    if pilot:
        print("WASSERSTEIN SMOKE PASSED. No scientific results saved.")
        return
    summary=[]
    for (p,v),items in itertools.groupby(rows,key=lambda r:(r['phase'],r['view'])):
        group=list(items)
        require(len(group)==6,'Missing pairs')
        prev=0.
        for i,r in enumerate(sorted(group,key=lambda r:r['p'])):
            prev=min(1.,max(prev,(6-i)*r['p']))
            r['p_holm']=prev
        summary.append(dict(phase=p,view=v,mean_D=np.mean([r['D'] for r in group]),
                            pooled_test_relative_rmse=errors[p] if v=='pooled' else ''))
        print(summary[-1])
    write_csv(folder/'pairs.csv',rows)
    write_csv(folder/'mean_D.csv',summary)
    (folder / 'COMPLETE').write_text('run', encoding='utf-8')
    print('WASSERSTEIN COMPLETE:',folder)

if __name__=='__main__':main()
