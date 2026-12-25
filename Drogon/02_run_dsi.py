"""Full-history Drogon DSI. Run after 01_train_rae.py (MODE='both' or 'separate')."""
import csv
import hashlib
import json
import runpy
from pathlib import Path
import numpy as np
from drogon_config import MASTER, REFERENCE, GENERATED

ACTION = "smoke"  # smoke: one-epoch networks; full: trained networks
MODE = "both"     # match 01_train_rae.py
RUN = "v01"
ALPHA = (12., 6., 4., 2.)
SEED = 2026


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load_decoder(folder, data, device):
    import torch
    cls = runpy.run_path(str(Path(__file__).with_name("01_train_rae.py")))["RAE"]
    model = torch.load(folder/"model.pt", map_location="cpu", weights_only=True)
    require([model[k] for k in ("n_t","n_q","n_h","n_l")] == [34,4,12,64], str(folder))
    net = cls(n_t=34, n_q=4, n_h=12, n_l=64)
    net.load_state_dict(model["state_dict"])
    net.to(device).eval()

    @torch.no_grad()
    def decode(z):
        a = net.decode(torch.as_tensor(z, dtype=torch.float32, device=device))
        return np.maximum((a.cpu().numpy().astype(float)-data["offset"])/data["scale"], 0.)
    return decode


def history(x):
    return x[:, :17].transpose(0,2,1).reshape(len(x),68)


def audit(d, prior, ids, k, names, m, decode):
    require(np.array_equal(ids,d["realization"]) and np.all(d["concept"]==k)
            and np.array_equal(names,d["names"]) and np.array_equal(m["days"],d["days"])
            and np.array_equal(m["hist"],d["hist"]), "Network and inputs disagree")
    parts = [d[key] for key in ("train","val","test")]
    require(list(map(len,parts)) == [76,10,9] and
            np.array_equal(np.sort(np.concatenate(parts)),np.arange(95)), "Invalid split")
    x = prior[parts[0]]*d["scale"]+d["offset"]
    require(np.allclose(x.min((0,1)),-1) and np.allclose(x.max((0,1)),1), "Scaler mismatch")
    residual = (prior-d["decoded"])[parts[2]]
    r = history(residual)
    require(np.allclose(residual,d["residuals"]) and
            np.allclose(r.T@r/len(r),d["C_rec_history"]), "Reconstruction errors disagree")
    delta = decode(d["latent"])-d["decoded"]
    require(np.max(abs(delta))<5 and np.sqrt(np.mean(delta**2))<0.5, "Check decoder and checkpoint")


def condition(d, decode, y, sd, noise):
    z = d["latent"].astype(float)
    current = d["decoded"]
    eye = np.eye(len(y))
    cov = np.diag(sd**2)+d["C_rec_history"]
    L = np.linalg.cholesky(cov+1e-12*eye)
    cycles = [current]
    for a, perturbation in zip(ALPHA,noise):
        h = history(current)
        b = h-h.mean(0)
        n = len(z)-1
        gain_t = np.linalg.solve(b.T@b/n+a*cov+1e-8*eye,b.T@(z-z.mean(0))/n)
        z += (y+np.sqrt(a)*perturbation@L.T-h)@gain_t
        current = decode(z)
        require(np.isfinite(current).all(),"Nonfinite decoded response")
        cycles.append(current)
    return np.stack(cycles)


def main():
    require(ACTION in ("smoke","full") and MODE in ("both","separate"),"Check ACTION and MODE")
    stage = "smoke" if ACTION=="smoke" else "train"
    src = GENERATED/"rae"/f"rae34_{RUN}_{MODE}_{stage}"
    if not (src/"COMPLETE").is_file():
        raise FileNotFoundError(f"Run 01_train_rae.py with ACTION='{stage}' and MODE='{MODE}' first: {src}")
    cfg = json.loads((src/"config.json").read_text())
    require(cfg["master_sha256"]==hashlib.sha256(MASTER.read_bytes()).hexdigest()
            and cfg["epochs"]==(1 if stage=="smoke" else 5000)
            and cfg["mode"]==MODE,"Wrong input or training run")
    with np.load(MASTER) as f, np.load(REFERENCE) as ref:
        m = {key:f[key] for key in ("prior","prior_concept","prior_realization","days","hist","names")}
        Y,S = ref["d_obs"],ref["sigma"]
        require(ref["r_true"]==51 and np.array_equal(ref["days"],m["days"][:17])
                and np.array_equal(ref["names"],m["names"])
                and np.array_equal(m["hist"],np.arange(34)<17)
                and Y.shape==S.shape==(17,8) and np.isfinite(Y).all()
                and np.isfinite(S).all() and np.all(S>0),"Reference mismatch")
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device=="cpu":
        torch.set_num_threads(1)
    print("Device:",device,"| Reference: 68 oil + 68 water | alpha:",ALPHA)
    if ACTION=="smoke":
        print("SMOKE ONLY. One-epoch networks; no scientific interpretation.")
    # Reuse perturbations across concepts and phases, as in the full-history experiment.
    noise = [np.random.default_rng(SEED+i).standard_normal((95,68)) for i in range(4)]
    dt = np.diff(np.r_[0,m["days"]])
    cycles = np.empty((10,2,5,95,34,4))
    rows, diag = [], []
    for k in range(1,11):
        sel = m["prior_concept"]==k
        for p, phase in enumerate(("oil","water")):
            sl = slice(4*p,4*p+4)
            prior = m["prior"][sel,:,sl]
            y, sd = Y[:,sl].T.ravel(), S[:,sl].T.ravel()
            folder = src/f"{phase}_M{k}"
            with np.load(folder/"data.npz") as f:
                d = dict(f)
            decode = load_decoder(folder,d,device)
            audit(d,prior,m["prior_realization"][sel],k,m["names"][sl],m,decode)
            seq = condition(d,decode,y,sd,noise)
            cycles[k-1,p] = seq

            def rms(x):
                return np.sqrt(np.mean(((history(x).mean(0)-y)/sd)**2))

            for i,x in enumerate(seq):
                diag.append([k,phase,i,rms(x)])
            for label,x in (("Prior",prior),("DSI",seq[-1])):
                lo,hi = np.percentile(history(x),[5,95],axis=0)
                volume = x.sum(-1)@dt/1e6
                rows.append([k,phase,label,rms(x),np.mean((lo<=y)&(y<=hi)),
                             *np.percentile(volume,[10,50,90])])
            print(f"M{k} {phase}: RMS prior / decoded / final: {rms(prior):.3f} / {rms(seq[0]):.3f} / {rms(seq[-1]):.3f}")
    out = GENERATED/"dsi"/f"{ACTION}_{MODE}_{RUN}"
    out.mkdir(parents=True,exist_ok=True)
    (out/"COMPLETE").unlink(missing_ok=True)
    np.savez_compressed(out/"cycles34.npz",cycles=cycles,days=m["days"],hist=m["hist"],
                        obs=Y,sigma=S,seed=SEED,alpha=ALPHA,names=m["names"],action=ACTION)
    for name,header,records in [
        ("cycles.csv","model phase cycle misfit",diag),
        ("summary.csv","model phase ensemble misfit coverage P10 P50 P90",rows)]:
        with (out/name).open("w",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header.split())
            writer.writerows(records)
    (out/"COMPLETE").write_text(f"{ACTION}: 10 concepts, two phases, four updates")
    print("DSI COMPLETE:",out)


if __name__=="__main__":
    main()
