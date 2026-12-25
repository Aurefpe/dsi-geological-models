"""Drogon prior separability sensitivity. Spyder F5.
Requires 01_train_rae.py (both), 04_run_wasserstein.py and drogon_config.py.
Smoke uses the one-epoch networks and three permutations. Full reuses step 04.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import csv
import hashlib
import json
import runpy
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.preprocessing import MinMaxScaler
from drogon_config import MASTER, GENERATED

ACTION = "smoke"   # check, smoke, full
RUN = "v01"
N_JOBS = 2
BASE = Path(__file__).resolve().parent
WS = runpy.run_path(str(BASE / "04_run_wasserstein.py"))
PAIRS = WS["PAIRS"]
SETTINGS = [("reference",34,64), ("raw",34,0),
            ("first_encoder",34,64), ("second_encoder",34,64),
            ("history",17,64), ("intermediate",26,64),
            ("latent16",34,16), ("latent128",34,128)]


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    tmp = path.with_suffix(".tmp")
    WS["write_csv"](tmp,rows)
    tmp.replace(path)


def check_inputs(src):
    cfg = json.loads((src/"config.json").read_text())
    if (cfg["master_sha256"] != hashlib.sha256(MASTER.read_bytes()).hexdigest()
            or cfg["mode"]!="both" or cfg["epochs"]!=(5000 if ACTION=="full" else 1)
            or (cfg["n_h"],cfg["n_l"],cfg["seed"])!=(12,64,2026)):
        raise ValueError("Training settings or inputs do not match")
    with np.load(MASTER) as f:
        m = {key:f[key] for key in ("prior","prior_concept","prior_realization","days","hist","names")}
    g = m["prior_concept"]
    split = np.full(950,-1)
    for k in range(1,11):
        idx = np.random.default_rng([2026,k]).permutation(np.flatnonzero(g==k))
        split[idx[:76]],split[idx[76:86]],split[idx[86:]] = 0,1,2
    WS["tasks"](src)  # pooled scalers and realization order
    for p,ph in enumerate(("oil","water")):
        sl = slice(4*p,4*p+4)
        for k in range(1,11):
            folder = src/f"{ph}_M{k}"
            if not (folder/"model.pt").is_file():
                raise FileNotFoundError(folder/"model.pt")
            with np.load(folder/"data.npz") as d:
                rows = g==k
                np.testing.assert_array_equal(d["realization"],m["prior_realization"][rows])
                np.testing.assert_array_equal(d["names"],m["names"][sl])
                np.testing.assert_array_equal(d["days"],m["days"])
                for i,key in enumerate(("train","val","test")):
                    np.testing.assert_array_equal(d[key],np.flatnonzero(split[rows]==i))
                tr = m["prior"][rows,:,sl][d["train"]]
                sc = MinMaxScaler((-1,1)).fit(tr.reshape(-1,4))
                np.testing.assert_allclose(d["scale"],sc.scale_)
                np.testing.assert_allclose(d["offset"],sc.min_)
    print("CHECK PASSED: 20 separate and 2 pooled networks, splits and scalers.")
    return m,split


def encode_all(src,ph,x,g,RAE,torch):
    # Apply a single concept's scaler AND encoder to both ensembles of a pair.
    enc = {}
    for k in range(1,11):
        folder = src/f"{ph}_M{k}"
        ck = torch.load(folder/"model.pt",map_location="cpu",weights_only=True)
        net = RAE(n_t=34,n_q=4,n_h=12,n_l=64)
        net.load_state_dict(ck["state_dict"])
        net.eval()
        with np.load(folder/"data.npz") as d, torch.no_grad():
            scaled = x*d["scale"]+d["offset"]
            enc[k] = net.encode(torch.tensor(scaled,dtype=torch.float32)).numpy()
            np.testing.assert_allclose(enc[k][g==k],d["latent"],atol=.005,rtol=.0001)
    return enc


def fit_window(x,split,nl,seed,epochs,RAE,torch,device):
    # Same optimizer, ordering and checkpoint selection as step 01, flexible n_t.
    tr,va,te = [np.flatnonzero(split==i) for i in range(3)]
    sc = MinMaxScaler((-1,1)).fit(x[tr].reshape(-1,4))
    scaled = sc.transform(x.reshape(-1,4)).reshape(x.shape)
    torch.manual_seed(seed)
    net = RAE(n_t=x.shape[1],n_q=4,n_h=12,n_l=nl).to(device)
    opt = torch.optim.Adam(net.parameters(),lr=1e-3)
    loss = torch.nn.MSELoss()
    data = torch.as_tensor(scaled,dtype=torch.float32,device=device)
    rng = np.random.default_rng(2026)
    best = float("inf")
    for epoch in range(1,epochs+1):
        net.train()
        order = rng.permutation(tr)
        for i in range(0,len(order),50):
            xb = data[order[i:i+50]]
            opt.zero_grad(set_to_none=True)
            err = loss(net(xb),xb)
            err.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val = loss(net(data[va]),data[va]).item()
        if not np.isfinite(val):
            raise ValueError("Nonfinite validation loss")
        if val < best:
            best = val
            state = {k:v.detach().clone() for k,v in net.state_dict().items()}
        if epoch==1 or epoch%250==0:
            print(f"  epoch {epoch}, best validation MSE {best:.6g}",flush=True)
    net.load_state_dict(state)
    with torch.no_grad():
        latent = net.encode(data)
        dec = net.decode(latent).cpu().numpy().astype(float)
        z = latent.cpu().numpy()
    rec = np.maximum(sc.inverse_transform(dec.reshape(-1,4)).reshape(x.shape),0.)
    return z, float(np.linalg.norm(x[te]-rec[te])/np.linalg.norm(x[te]))


def main():
    if ACTION not in ("check","smoke","full"):
        raise ValueError("Invalid ACTION")
    full = ACTION=="full"
    src = GENERATED/"rae"/f"rae34_{RUN}_both_{'train' if full else 'smoke'}"
    if not (src/"COMPLETE").exists():
        raise FileNotFoundError(f"Run step 01 with MODE='both' first: {src}")
    m,split = check_inputs(src)
    if ACTION=="check":
        return
    refdir = GENERATED/"wasserstein"/f"full_both_{RUN}"
    if full and not (refdir/"COMPLETE").is_file():
        raise FileNotFoundError("Run step 04 in full mode first")
    stage = runpy.run_path(str(BASE/"01_train_rae.py"))
    torch,RAE,device = stage["torch"],stage["RAE"],stage["DEVICE"]
    if torch is None:
        raise ImportError("PyTorch is required for smoke or full")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    B,epochs = (9999,5000) if full else (3,1)
    print("Device:",device,"| epochs:",epochs,"| partitions:",B)
    if not full:
        print("SMOKE ONLY: no scientific estimates will be saved.")
    out = GENERATED/"sensitivity"/f"full_both_{RUN}"
    if full:
        out.mkdir(parents=True,exist_ok=True)
        (out/"COMPLETE").unlink(missing_ok=True)
    g = m["prior_concept"]
    summary,all_rows = [],[]
    for p,ph in enumerate(("oil","water")):
        x = m["prior"][:,:,4*p:4*p+4]
        enc = encode_all(src,ph,x,g,RAE,torch)
        with np.load(src/f"{ph}_ALL"/"data.npz") as f:
            ref = dict(f)
        for name,nt,nl in SETTINGS:
            print(ph,name,flush=True)
            err = ""
            v = None
            if name=="reference":
                v = ref["latent"]
                err = float(np.linalg.norm(ref["residuals"])/np.linalg.norm(x[ref["test"]]))
            elif name=="raw":
                v = (x*ref["scale"]+ref["offset"]).reshape(950,-1)
            if full and name in ("reference","raw"):
                file = "drogon_w2_pairs.csv" if name=="reference" else "drogon_w2_raw.csv"
                rows = [r for r in read(refdir/file) if r["phase"]==ph]
            else:
                if not name.endswith("_encoder") and v is None:
                    v,err = fit_window(x[:,:nt],split,nl,2026+p,epochs,RAE,torch,device)
                jobs = []
                for j,(a,b) in enumerate(PAIRS):
                    if name.endswith("_encoder"):
                        v = enc[a if name=="first_encoder" else b]
                    pair_x = np.vstack([v[g==a],v[g==b]]).astype(float)
                    jobs.append(delayed(WS["pair"])(ph,name,j,pair_x,B))
                rows = Parallel(n_jobs=N_JOBS,backend="loky")(jobs)
            if [(int(r["A"]),int(r["B"])) for r in rows]!=PAIRS or any(int(r["partitions"])!=B for r in rows):
                raise ValueError("Pair order or permutation count mismatch")
            mean = float(np.mean([float(r["D"]) for r in rows]))
            if not np.isfinite(mean):
                raise ValueError("Nonfinite mean distance")
            summary.append(dict(phase=ph,setting=name,steps=nt,latent=nl,mean_D=mean,
                                relative_RMSE=err,permutations=B))
            records = [dict(setting=name,**{k:r[k] for k in ("phase","A","B","W2","Wn","W0","D","p")}) for r in rows]
            all_rows.extend(records)
            if full:
                save(out/f"{ph}_{name}.csv",records)
    if full:
        save(out/"summary.csv",summary)
        save(out/"pairs.csv",all_rows)
        (out/"COMPLETE").write_text("16 settings across phases, 720 pair comparisons")
        print("SENSITIVITY COMPLETE:",out)
    else:
        print("SENSITIVITY SMOKE PASSED: 16 phase/settings, 720 comparisons. No scientific results saved.")


if __name__=="__main__":
    main()
