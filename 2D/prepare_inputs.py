"""Validate the selected 2D observations and export a readable CSV."""
import csv
import numpy as np
from config import ROOT, DATA, DAYS, STEPS, CHANNELS, CONCEPTS, N

LABELS = [f"{v} P{i}" for v in ("oil", "water") for i in range(1, 6)]


def load_rates(name):
    with np.load(DATA / (name + ".npz"), allow_pickle=False) as f:
        np.testing.assert_array_equal(f["days"], DAYS)
        np.testing.assert_array_equal(f["names"], CHANNELS)
        n = 1 if name == "truth" else N
        np.testing.assert_array_equal(f["member_id"], [f"Model{i+1}" for i in range(n)])
        x = f["rates"]
    shape = (55, 10) if name == "truth" else (N, 55, 10)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"Invalid rates in {name}")
    return x


def load_observations():
    """One record per active rate, in phase/well/time order."""
    with np.load(DATA / "observations_2d.npz", allow_pickle=False) as f:
        a = dict(f)
    i, j = a["time_index"], a["channel_index"]
    if any(v.shape != (188,) for v in a.values()):
        raise ValueError("Expected 188 entries per field")
    if not (np.all((0 <= i) & (i < len(STEPS))) and np.all((0 <= j) & (j < len(LABELS)))):
        raise ValueError("Invalid observation coordinates")
    if not np.all(np.diff(j * len(STEPS) + i) > 0):
        raise ValueError("Duplicated or unsorted observations")
    np.testing.assert_array_equal(np.bincount(j), [27]*5 + [9, 19, 4, 11, 10])
    np.testing.assert_array_equal(a["obs_days"], DAYS[STEPS[i]])
    np.testing.assert_array_equal(a["names"], np.asarray(LABELS)[j])
    if not np.isfinite(a["d_obs"]).all() or np.any(a["sig"] <= 0):
        raise ValueError("Invalid measurements or uncertainties")
    return a


def prepare():
    for angle in CONCEPTS:
        load_rates(f"prior_{angle}")
    a = load_observations()
    truth = load_rates("truth")[STEPS[a["time_index"]], a["channel_index"]]
    np.testing.assert_array_equal(a["d_true"], truth)
    np.testing.assert_allclose(a["sig"], np.maximum(0.05 * truth, 0.317974))
    out = ROOT / "generated"
    out.mkdir(exist_ok=True)
    with (out / "observations_188.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["day", "phase", "well", "rate_m3_day", "sd_m3_day"])
        for day, label, rate, sd in zip(a["obs_days"], a["names"], a["d_obs"], a["sig"]):
            writer.writerow([day, *label.split(), rate, sd])
    print("Verified four priors and 188 observations (135 oil and 53 water).")
    print(out / "observations_188.csv")


if __name__ == "__main__":
    prepare()
