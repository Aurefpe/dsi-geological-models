"""Prior separability for Drogon. Run after 01_train_rae.py, not dependent on DSI or LOO.
Dependencies: numpy, scipy, joblib. Smoke uses three partitions and saves no scores.
"""
import csv
import hashlib
import itertools
import json
import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from drogon_config import MASTER, GENERATED

ACTION = "smoke"    # check, smoke, full
MODE = "both"       # match 01_train_rae.py: both or pooled
RUN = "v01"
N_JOBS = 2          # use 1 for serial execution
PAIRS = list(itertools.combinations(range(1, 11), 2))


def pair(phase, view, index, x, partitions):
    """Normalized W2 and its finite-sample reference for one pair of concepts."""
    a, b = PAIRS[index]
    n = len(x) // 2
    cost = cdist(x, x, "sqeuclidean")
    total = np.sum((x - x.mean(0))**2) / n

    def distance(order):
        i, j = order[:n], order[n:]
        matrix = cost[i[:, None], j]
        r, c = linear_sum_assignment(matrix)
        w = np.sqrt(matrix[r, c].mean())
        delta = x[i].mean(0) - x[j].mean(0)
        # Sum of both within-group mean squared radii, recomputed per partition.
        variance = total - 0.5 * delta.dot(delta)
        if not np.isfinite(variance) or variance <= 0:
            raise ValueError(f"Invalid spread: {phase} {view} M{a} M{b}")
        return w, w / np.sqrt(variance)

    w, wn = distance(np.arange(2*n))
    rng = np.random.default_rng([2026, index])
    null = np.array([distance(rng.permutation(2*n))[1] for _ in range(partitions)])
    w0 = null.mean()
    return dict(phase=phase, view=view, A=a, B=b, W2=w, Wn=wn, W0=w0,
                D=np.sqrt(max(0., wn**2 - w0**2)),
                p=(1 + int((null >= wn).sum())) / (partitions + 1),
                partitions=partitions)


def tasks(src):
    with np.load(MASTER, allow_pickle=False) as m:
        prior = m["prior"]
        ids, groups = m["prior_realization"], m["prior_concept"]
        days, names = m["days"], m["names"]
    if (prior.shape != (950,34,8) or not np.isfinite(prior).all()
            or len(np.unique(ids)) != 950 or not np.array_equal(ids//100+1, groups)
            or not np.array_equal(np.sort(groups), np.repeat(np.arange(1,11),95))):
        raise ValueError("Unexpected prior ensemble or realization IDs")
    split = np.full(950, -1)
    for k in range(1,11):
        idx = np.random.default_rng([2026,k]).permutation(np.flatnonzero(groups == k))
        split[idx[:76]], split[idx[76:86]], split[idx[86:]] = 0, 1, 2
    jobs = []
    for p, phase in enumerate(("oil","water")):
        sl = slice(4*p,4*p+4)
        x = prior[:,:,sl]
        with np.load(src / (phase+"_ALL") / "data.npz", allow_pickle=False) as f:
            for key, expected in [("realization",ids), ("concept",groups), ("days",days),
                                  ("names",names[sl]), ("hist",days<=1124)]:
                np.testing.assert_array_equal(f[key], expected, err_msg=phase+" "+key)
            for i,key in enumerate(("train","val","test")):
                np.testing.assert_array_equal(f[key], np.flatnonzero(split == i))
            scaled = x*f["scale"] + f["offset"]
            train = scaled[split == 0]
            np.testing.assert_allclose(train.min((0,1)), -1)
            np.testing.assert_allclose(train.max((0,1)), 1)
            np.testing.assert_allclose((x-f["decoded"])[split == 2],f["residuals"])
            z = f["latent"].astype(float)
        if z.shape != (950,64) or not np.isfinite(z).all():
            raise ValueError("Invalid pooled latent coordinates: "+phase)
        for view, v in [("pooled",z), ("raw",scaled.reshape(950,-1))]:
            for index,(a,b) in enumerate(PAIRS):
                jobs.append((phase,view,index,np.vstack([v[groups==a],v[groups==b]])))
    return jobs


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    if ACTION not in ("smoke","check","full") or MODE not in ("both","pooled"):
        raise ValueError("Check ACTION and MODE")
    stage = "train" if ACTION=="full" else "smoke"
    src = GENERATED/"rae"/f"rae34_{RUN}_{MODE}_{stage}"
    if not (src/"COMPLETE").is_file():
        raise FileNotFoundError(f"Run 01_train_rae.py with ACTION='{stage}' and MODE='{MODE}': {src}")
    cfg = json.loads((src/"config.json").read_text())
    if (cfg["master_sha256"] != hashlib.sha256(MASTER.read_bytes()).hexdigest()
            or cfg["mode"] != MODE or cfg["epochs"] != (5000 if stage=="train" else 1)
            or cfg["seed"] != 2026 or (cfg["n_h"],cfg["n_l"]) != (12,64)):
        raise ValueError("Unexpected input or training settings")
    jobs = tasks(src)
    print("Pooled networks:", src)
    print(f"Inputs OK: {len(jobs)} comparisons (45 pairs x 2 phases x 2 representations). No observations used.")
    if ACTION == "check":
        return
    partitions = 9999 if ACTION=="full" else 3
    print(ACTION, "| partitions per comparison:",partitions,flush=True)
    rows = Parallel(n_jobs=N_JOBS, backend="loky", verbose=5)(
        delayed(pair)(*job,partitions) for job in jobs)
    if len(rows)!=180 or not np.isfinite([[r[k] for k in ("W2","Wn","W0","D","p")] for r in rows]).all():
        raise ValueError("Missing or invalid distances")
    if ACTION=="smoke":
        print("WASSERSTEIN SMOKE PASSED. No scientific results saved.")
        return
    summary = []
    for phase in ("oil","water"):
        for view in ("pooled","raw"):
            group = [r for r in rows if r["phase"]==phase and r["view"]==view]
            # Holm adjustment across the 45 pairs within this phase and representation.
            q = 0.
            for i,r in enumerate(sorted(group,key=lambda r:r["p"])):
                q = max(q,min(1.,(len(group)-i)*r["p"]))
                r["p_holm"] = q
            summary.append(dict(phase=phase,view=view,pairs=len(group),
                                mean_D=np.mean([r["D"] for r in group]),partitions=partitions))
            print(summary[-1])
    out = GENERATED/"wasserstein"/f"full_{MODE}_{RUN}"
    out.mkdir(parents=True,exist_ok=True)
    (out/"COMPLETE").unlink(missing_ok=True)
    write_csv(out/"drogon_w2_pairs.csv",[r for r in rows if r["view"]=="pooled"])
    write_csv(out/"drogon_w2_raw.csv",[r for r in rows if r["view"]=="raw"])
    write_csv(out/"summary.csv",summary)
    (out/"COMPLETE").write_text("180 comparisons, 9999 partitions each")
    print("WASSERSTEIN COMPLETE:",out)


if __name__=="__main__":
    main()
