# Drogon | Prior separability and predictive model comparison

This workflow starts from simulated production responses, not geological decks.
No ERT posteriors, model checkpoints, prediction tables or fitted scalers are supplied.
The production responses are derived from Equinor's Drogon benchmark and are distributed under CC BY-SA 4.0 (see ../DATA_NOTICE.md).

## Run in order

Install the packages in requirements.txt in the Python environment used by Spyder.
Run each file with F5, or use Python from this directory.

1. Run prepare_inputs.py. This checks the prior and truth IDs and writes generated/truth_mapping.csv and generated/loo_observations.npz.
2. Run 01_train_rae.py with ACTION = "check" and MODE = "both" to inspect splits and scaling without training.
3. Change ACTION to "smoke" and run again. One epoch for each of 22 networks tests the pipeline only.
4. For scientific training set ACTION to "train". This runs 5000 epochs, restoring the checkpoint with the lowest validation MSE. Completed networks are reused within the same run. Change RUN for a fresh experiment. CPU and CUDA are selected automatically.

The output directory is generated/rae/rae34_<RUN>_<MODE>_<ACTION>. The COMPLETE marker indicates that all requested networks finished. Do not use smoke outputs for analysis.

## Data conventions

data/drogon_master_v01.npz contains 950 iteration-zero prior responses (95 per concept) and 50 disjoint noise-free simulations (five per concept). Each profile contains 34 report times and eight rates in Sm3/day, oil A1-A4 followed by water A1-A4. The first 17 dates through day 1124 form the history. Realization IDs are global and zero-based. Truth IDs are one-based.

data/reference_history.npz is the fixed measured history for full-history comparison (M1, realization 51). It is not used to generate the repeated cross-validation observations.

For LOO-CV, the synthetic observation SD is the larger of 5% of the noise-free rate and 1% of the maximum noise-free rate over all 34 times for that well and phase. Independent Gaussian perturbations use the seed, zero-based truth row and phase index. Negative observations are clipped to zero. The 32 components with zero production in every prior are set to zero, not removed. All 136 components remain. Arrays obs and sd have shape (5 seeds, 50 truths, 2 phases, 68 rates), in well-major order within each phase.

## Training

Each concept uses 76 training, 10 validation and 9 test members. The two pooled networks use the same partitions across concepts (760/100/90). Each scaler is fitted only to training rows. Hidden size is 12 and latent dimension is 64. The 20 concept-specific networks support conditioning; pooled networks support prior separability. The history reconstruction-error matrix is the uncentered second moment of held-out test residuals in physical units. No truth is used for training, scaling or reconstruction-error estimation.

## Workflow after training

Install with `python -m pip install -r requirements.txt` in the interpreter used for execution.
Keep MODE set to "both" and RUN set to "v01" throughout. Keep the original script filenames.
After the one-epoch smoke run of step 01, run steps 02 through 06 with ACTION set to "smoke".
Do not use one-epoch outputs for analysis.

For the complete experiment, use ACTION = "train" in 01, then ACTION = "full" in 02–06.

| File | Purpose |
| --- | --- |
| 02_run_dsi.py | Four full-history latent updates (12, 6, 4, 2), fixed reference history, 136 observations. |
| 03_run_loocv.py | 17 time blocks, 128 rates for conditioning and 8 held out per fold. Uses the loader from 02, not its posterior. Reports censored scores, two alternatives, stacking, truth-level bootstrap and permutation results. |
| 04_run_wasserstein.py | 45 model pairs per phase in pooled latent and scaled response spaces. Full mode uses 9999 partitions; smoke uses 3. |
| 05_sensitivity.py | Includes two encoder comparisons, shorter profiles and alternative latent sizes. Full mode reuses step 04. Relative RMSE is a fraction, not a percentage. |
| 06_plot_results.py | PNG files at 350 dpi in generated/figures. Prior only, smoke or full. |

Steps 03–05 do not retain scientific scores in smoke mode. In full mode 06 reads the latest completed matching LOO folder unless LOO_FOLDER specifies its name. The selection plot shows how often each model wins, not the number of correct identifications. The dashed line is equal allocation. The fixed reference history and the 50-history evaluation are distinct experiments.

Use a fresh RUN name across all scripts when changing training settings. Full computation is expensive. Change N_JOBS in 04 and 05 to control parallel workers. Training and numerical results can vary by library version and hardware. Generated results stay local; this package does not reproduce a separate model-based ERT assimilation or its comparison figures.
