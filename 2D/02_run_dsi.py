"""Full-history 2D DSI. Place beside 01_train_rae.py in the 188-rate package."""
from pathlib import Path
import argparse
import importlib.util
import json
import numpy as np
from config import ROOT, DATA, DAYS, STEPS, OUTPUT, RUN, CONCEPTS, PHASES, N, LATENT, BATCH
from prepare_inputs import load_observations, load_rates

# Spyder: edit these settings, save, then press F5.
DSI_ACTION = "smoke"  # check = inputs only; smoke = 0 degrees; run = all concepts
RAE_RUN = RUN         # v01 by default
DSI_RUN = "v01"       # change for a new output folder
ALPHA = (12., 6., 4., 2.)
DSI_SEED = 2026

# Use exactly the training architecture and train-only normalization.
spec = importlib.util.spec_from_file_location("rae_training", ROOT / "01_train_rae.py")
ra = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ra)


def selection(obs, p):
    j = obs["channel_index"]
    mask = j // 5 == p
    idx = (j[mask] % 5) * len(STEPS) + obs["time_index"][mask]
    y, sd = obs["d_obs"][mask], obs["sig"][mask]
    ra.require(len(idx) == (135, 53)[p] and np.all(np.diff(idx) > 0), "Invalid order")
    ra.require(np.isfinite(sd).all() and np.all(sd > 0), "Invalid measurement SD")
    return idx, y, sd


def history(x):
    return x[:, STEPS, :].transpose(2, 1, 0).reshape(5 * len(STEPS), -1)


def condition(z0, d, decode, idx, y, sd, cr, p):
    """Matched standardized draws across concepts, independent between phases."""
    z = z0.astype(float, copy=True)
    n = len(z)
    C = np.diag(sd**2) + cr[np.ix_(idx, idx)]
    L = np.linalg.cholesky(C)
    rng = np.random.default_rng([DSI_SEED, p])
    cycles, latents = [d.astype(np.float32)], [z.copy()]
    for a in ALPHA:
        h = history(d)[idx]
        H = (h - h.mean(1, keepdims=True)) / np.sqrt(n - 1)
        Z = (z - z.mean(0)) / np.sqrt(n - 1)
        A = H @ H.T + a * C
        gain = np.linalg.solve((A + A.T) * 0.5, H @ Z).T
        noise = L @ rng.standard_normal((len(idx), n))
        z += (gain @ (y[:, None] + np.sqrt(a) * noise - h)).T
        d = decode(z)
        ra.require(np.isfinite(z).all() and np.isfinite(d).all(), "Non-finite update")
        cycles.append(d.astype(np.float32))
        latents.append(z.copy())
    return np.stack(cycles), np.stack(latents), C


def load_network(folder, c, ph, prior, action, device):
    import torch
    base = str(folder / ra.leaf(c, ph) / ra.tag(c, ph))
    meta = json.loads(Path(base + "_manifest.json").read_text(encoding="utf-8"))
    ra.require(meta["action"] == action and meta["mode"] == "separate"
               and meta["concepts"] == [c] and meta["phase"] == ph
               and meta["variables"] == ra.variables(ph) and meta["training_only_scaler"]
               and meta["data_sha256"][c] == ra.sha(ra.prior_path(c))
               and meta["seed"] == ra.SEED and meta["obs_steps"] == STEPS.tolist(),
               "Incompatible training artifacts: " + base)
    split = ra.split([c], ra.SEED)
    with np.load(base + "_split.npz") as f:
        for key, ids in zip(("train", "val", "test"), split):
            np.testing.assert_array_equal(f[key], ids)
    # Recreate the scaler with the exact training subset; no pickle loading.
    scaler, _, _ = ra.normalize(prior, split)
    z = np.load(base + "_latent.npy").astype(float)
    ra.require(z.shape == (N, LATENT) and np.isfinite(z).all(), "Invalid latent prior")
    net = ra.make_net()
    net.load_state_dict(torch.load(base + "_final.pt", map_location="cpu", weights_only=True))
    net.to(device).eval()

    @torch.no_grad()
    def decode(latent):
        batches = torch.as_tensor(latent, dtype=torch.float32).split(BATCH)
        y = torch.cat([net.decode_latent(b.to(device)).cpu() for b in batches]).numpy()
        x = scaler.inverse_transform(y.reshape(-1, 5)).reshape(y.shape)
        return np.maximum(x, 0.).astype(float)

    d = decode(z)
    archived = np.load(base + "_reconstructed_original.npy")
    np.testing.assert_allclose(d, archived, atol=.005, rtol=1e-4,
                               err_msg="Decoder differs from training reconstruction: " + base)
    test = split[2]
    with np.load(base + "_crec.npz") as f:
        np.testing.assert_array_equal(f["test"], test)
        np.testing.assert_array_equal(f["variables"], ra.variables(ph))
        np.testing.assert_array_equal(f["time_days"], DAYS)
        np.testing.assert_allclose(f["residuals"], prior[test] - archived[test])
        R = history(f["residuals"]).astype(float)
    cr = R @ R.T / R.shape[1]
    np.testing.assert_allclose(cr, np.load(base + "_C_rec_history.npy"), atol=1e-9)
    return z, d, decode, cr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=["check", "smoke", "run"], default=DSI_ACTION)
    parser.add_argument("--rae-run", default=RAE_RUN)
    parser.add_argument("--run", default=DSI_RUN)
    args = parser.parse_args()
    ra.require(args.action in ("check", "smoke", "run"), "Invalid DSI_ACTION")
    for name in (args.rae_run, args.run):
        ra.require(name and all(ch.isalnum() or ch in "-_" for ch in name), "Invalid run ID")
    ra.require(min(ALPHA) > 0 and np.isclose(sum(1 / a for a in ALPHA), 1), "Invalid alpha")
    obs = load_observations()
    inputs = [selection(obs, p) for p in range(2)]
    print("Observations: 135 oil + 53 water. Four updates:", ALPHA)
    if args.action == "check":
        for c in CONCEPTS:
            load_rates("prior_" + c)
        print("Input checks passed. No network loaded or update performed.")
        return

    smoke = args.action == "smoke"
    source = "smoke" if smoke else "train"
    concepts = CONCEPTS[:1] if smoke else CONCEPTS
    folder = OUTPUT / f"separate_{source}_{args.rae_run}"
    marker = folder / "COMPLETE"
    ra.require(marker.is_file() and marker.read_text().strip() == source,
               f"Missing completed separate {source} run: {folder}")
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print("Device:", device, "| RAE:", folder)
    if smoke:
        print("SMOKE ONLY: one-epoch networks, not scientific results.")
    out = ROOT / "generated" / "dsi" / f"{args.action}_{args.run}"
    if out.exists():
        raise FileExistsError(f"{out} already exists. Change DSI_RUN or --run.")
    out.mkdir(parents=True)
    rows = []
    for c in concepts:
        x = load_rates("prior_" + c)
        for p, ph in enumerate(PHASES):
            prior = x[:, :, 5*p:5*p+5]
            idx, y, sd = inputs[p]
            z, d, decode, cr = load_network(folder, c, ph, prior, source, device)
            cycles, latent, C = condition(z, d, decode, idx, y, sd, cr, p)
            np.savez(out / f"{ph}_{c}.npz", prior=prior, cycles=cycles, latent=latent,
                     zpost=latent[-1], C_total=C, C_rec=cr[np.ix_(idx, idx)],
                     measurement_sd=sd, observations=y, well_major_indices=idx,
                     days=DAYS, obs_steps=STEPS, variables=ra.variables(ph), alpha=ALPHA,
                     seed=DSI_SEED, concept=c, phase=ph, smoke=smoke)
            scores = []
            for k, ensemble in enumerate([prior, *cycles], start=-1):
                err = history(ensemble)[idx].mean(axis=1, dtype=float) - y
                rms = float(np.sqrt(np.mean((err / sd)**2)))
                rows.append(dict(concept=c, phase=ph, cycle=k, n_obs=len(y),
                                 rms_misfit_measurement_sd=rms))
                scores.append(round(rms, 3))
            print(ph, c, "| RMS prior, decoded prior, cycles 1-4:", scores)
    ra.write_csv(out / "misfit.csv", rows)
    meta = dict(action=args.action, networks=folder.name, concepts=concepts, alpha=ALPHA,
                seed=DSI_SEED, device=str(device), torch=str(torch.__version__),
                numpy=np.__version__, observations_sha256=ra.sha(DATA / "observations_2d.npz"))
    (out / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "COMPLETE").write_text(args.action, encoding="utf-8")
    print("DSI COMPLETE:", out)


if __name__ == "__main__":
    main()
