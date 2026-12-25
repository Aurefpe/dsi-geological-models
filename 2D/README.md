# 2D production-response inputs

Run `python prepare_inputs.py` with Python 3 and NumPy.
No fitted models, ERT output, or posterior results are included.

- Each prior archive holds 1,000 simulated members in Model1 through Model1000 order.
  The filename gives the variogram azimuth in degrees. The truth is from the 45-degree concept.
- The rates array is (member, report time, channel), or (time, channel) for truth.
  Channels are surface oil rates for P1–P5 followed by water rates in the same well order, in m³/day.
  The arrays preserve the original well rates, not the field totals. Days follow the physical
  report schedule by row, not the original TIME counter. source_sha256 identifies the source pickle.
- The only observation input is data/observations_2d.npz. It contains 188 selected
  measurements (135 oil, 53 water) from the source use mask, corresponding to
  measured rates above 5 m³/day. No runtime filtering or imputation is needed.
  Every field has 188 entries ordered by phase, well and day. d_obs, d_true and
  sig are the measured rate, noise-free rate and measurement SD in m³/day.
  obs_days and names identify each record. time_index refers to the 27 observation
  dates (not the full simulator grid); channel_index refers to the 10 channels.
  Both indices are zero-based. For a phase-specific history covariance, select
  rows and columns using (channel_index % 5) * 27 + time_index within that phase.
  Measurement SD is max(0.05 × noise-free rate, 0.317974).
- prepare_inputs.py validates these records and exports generated/observations_188.csv.
  The old dense observation loader must not be used with this compact format.
  Never use the truth as training data.
- These NPZ inputs replace the original pandas pickles. Legacy training scripts require
  a loader change. This package does not implement the older 270-rate workflow.

## RAE training

Use a dedicated Python environment (reference Python 3.12). From this directory run
`python -m pip install -r requirements.txt` if the dependencies are not already installed.
For GPU training use a compatible CUDA build of PyTorch. The requirements list is
not a lockfile. Archived pooled training used Python 3.12.10, torch 2.11.0+cu128,
NumPy 2.5.4 and scikit-learn 1.9.1. Results may vary across platforms.

Run these in order from the 2D directory:

```bash
python prepare_inputs.py
python 01_train_rae.py --action check --mode both
python 01_train_rae.py --action smoke --mode both
python 01_train_rae.py --action train --mode separate
python 01_train_rae.py --action train --mode pooled
```

In Spyder set ACTION, MODE and RUN in config.py, restart the kernel after edits
and run 01_train_rae.py with F5. No command-line arguments are necessary.
The default check reads only prior profiles and tests splits and normalization.
Smoke runs one epoch for both phases of the first concept and both pooled networks.
Smoke checkpoints are not for scientific use. The training script does not read
observations or truth. The preparation command is only required for later analyses.

Separate training produces eight concept-specific networks for DSI. Pooled training
produces two networks for prior separability. Both use 100 LSTM units, 64 latent
coordinates and seed 42. Split sizes per concept are 800/100/100. Separate jobs
restart the split generator; pooled jobs draw consecutive permutations in concept order.
Oil and water use matching splits within a mode. The scaler is fit on training data
only; held-out values beyond the training range are reported, not clipped.
Validation selects the checkpoint. Test residuals use nonnegative decoded rates.

Outputs go to generated/rae/{mode}_{action}_{run}/. A COMPLETE marker is written
only after all jobs finish. Use --run v02 for a fresh run; existing folders are
not overwritten. Both modes save split IDs (zero-based within each concept),
checkpoint, locally fitted scaler, latent vectors, reconstructions, errors, metrics,
and run metadata. Only load locally trusted checkpoints and pickles. Full runs save
350 dpi PNG diagnostics. Separate runs also save the uncentered second moment
R R^T / 100 over the test members for all 135 history coordinates per phase
(well-major, then time). Downstream analyses must select the matching rows and
columns using the observation indices and fold. Pooled residuals are diagnostic only.

## Full-history DSI (02_run_dsi.py)

Run from this folder after input preparation. No ERT results or pooled weights are needed.
The check mode verifies the input layout only. Smoke uses the two separate one-epoch
networks for 0 degrees. Use these commands for the relevant stage:

    python 02_run_dsi.py --action check
    python 02_run_dsi.py --action smoke
    python 02_run_dsi.py --action run

The last command requires the eight fully trained separate networks. For Spyder,
edit DSI_ACTION in 02_run_dsi.py (default smoke). RAE_RUN selects the input
run from config.RUN; DSI_RUN names the output. For repeat runs change DSI_RUN
or use --run v02. Keep generated/rae/ in place. No runs are overwritten.

Outputs in generated/dsi/{action}_{run} include misfit.csv, a manifest, a COMPLETE
marker and one NPZ per phase and concept. Cycle -1 is the simulator prior (prior),
0 is the decoded prior and 1–4 are decoded updates (cycles). RMS uses the observation
SD only. The update uses the sum of measurement and reconstruction covariance.
Smoke scores are for testing only. This stage does not perform cross-validation.

## Grouped LOO-CV (03_run_loocv.py)

Install SciPy in the same environment as PyTorch. Keep 02_run_dsi.py beside
03_run_loocv.py. The latter imports the loader, not full-history posterior results.
Every fold starts from the decoded prior. All measured rates at a report date
are held out together. Scores use a Gaussian mixture on the selected rates,
not a likelihood conditional on selection. An absent phase has no score or coverage entry.

    python 03_run_loocv.py --action check
    python 03_run_loocv.py --action smoke
    python 03_run_loocv.py --action run

Spyder: set LOO_ACTION (default smoke). Check validates all folds without PyTorch.
Smoke uses the separate one-epoch networks for 0 degrees on days 30 and 3900 only.
Full runs require eight fully trained separate networks. Five seeds are used;
the circular block bootstrap uses the first seed only, with 10,000 replicates
and blocks of three dates. Results are in generated/loocv/{action}_{run}/.
Change LOO_RUN or --run to avoid overwriting a prior run. Only full runs write
summary.csv, phase_by_seed.csv, fold_scores.csv, summary.npz and per-seed NPZ files.

## Prior separability (04_run_wasserstein.py)

The default Spyder action, smoke, needs only the two pooled one-epoch training
outputs. It does not use truth, observations, DSI posteriors or LOO scores.
Run these commands from the 2D directory for the corresponding stages:

    python 04_run_wasserstein.py --action smoke
    python 04_run_wasserstein.py --action check
    python 04_run_wasserstein.py --action run

Smoke uses three permutations with 1,000 members per concept, all six pairs,
oil and water, pooled coordinates and scaled profiles. It saves no estimates.
Check validates full training artifacts. Run uses 999 permutations and adds
two views per pair: each concept's encoder applied to both ensembles. The
latter require eight trained separate RAEs. Use --no-separate to omit those
views. In Spyder edit WS_ACTION, RAE_RUN, SEPARATE or N_JOBS near the top.
The default is two parallel workers; reduce to one if necessary.

The full run writes generated/wasserstein/<protocol ID>/ and reuses completed
pair files on restart with the same configuration. In pairs.csv, W2 is the
quadratic transport distance, Wn divides it by the square root of the sum
of the two total variances, W0 is the mean permuted Wn, and D is
sqrt(max(Wn^2 - W0^2, 0)). p is the upper-tail permutation value with a
plus-one correction. p_holm adjusts for six pairs within phase and view.
Treat the concept-specific encoder comparisons as descriptive because the
encoders were trained using the original concept labels. mean_D.csv gives
the mean of the six D values by phase and view.

## 05 — Sensitivity of prior separability

Run 05_sensitivity.py with F5 (SENS_ACTION defaults to "smoke") or use:

    python 05_sensitivity.py --action check
    python 05_sensitivity.py --action smoke
    python 05_sensitivity.py --action run

Check verifies subsets and train-only normalization for all twelve phase/configuration
combinations. Smoke trains one pooled RAE per phase for one epoch on 95 members per
concept, then uses three permutations per pair. It does not need previous checkpoints.
Smoke outputs are not scientific estimates.

Run requires the completed pooled training from 01 and matching full results from 04.
If multiple reference directories match, choose one using --reference or REFERENCE.
The baseline is 64 latent coordinates, 1000 members per concept and 55 report times.
One factor at a time changes to 16 or 128 coordinates, 95 or 500 members, or the first
30 or 43 report times. Each alternative retrains a pooled encoder for each phase.
Nested subsets change both the training and distance samples. Split boundaries are
floor(0.8 N) and floor(0.9 N) per concept. All settings use the same 6 model pairs.
The t suffix is the zero-based last time index. No observations or LOO scores are used.

Full outputs are in generated/sensitivity/run_<protocol ID>/sensitivity.csv (14 rows
including the two reference rows). test_relative_rmse is a fraction. Each setup
folder contains the original member mapping, training outputs and pairwise distances.
Rerunning with the same protocol reuses completed training and pair files.

## 06 — Figures and tables

Run 06_plot_results.py with F5 (PLOT_ACTION = "smoke") or choose:

    python 06_plot_results.py --action prior
    python 06_plot_results.py --action smoke
    python 06_plot_results.py --action run

Prior needs no training. It uses the 188 selected measurements only. Water breakthrough
is counted when a well exceeds 5 m³/day at least once at the 27 observation dates.
Smoke needs completed separate 01, 02 and 03 smoke runs. Only the prior plot and
breakthrough table use original simulations alone. Diagnostic previews use the
0-degree one-epoch network, not the 45-degree reference used in the full RAE figure.
Full mode requires complete outputs from 01–05. For multiple full sensitivity runs
set SENS_DIR. Outputs in generated/figures include PNGs (at least 350 dpi), CSVs,
and Table_2.tex (booktabs). The 2D heatmap covers only the 2D panels of Figure C.1.
ERT comparisons, geological maps and Drogon panels are outside this package.
