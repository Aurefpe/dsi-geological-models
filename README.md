# Predictive discrimination of geological conceptual models

This repository compares geological interpretations using production histories. Recurrent autoencoders (RAEs) represent simulated production profiles for data-space inversion (DSI). Grouped leave-one-out cross-validation tests prediction at withheld report times. A separate permutation-adjusted Wasserstein analysis measures how far apart the prior response ensembles are, without using observations.

| Case | Models | Prior members per model | Histories for cross-validation | Observations per history | Time blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| [2D synthetic reservoir](2D/README.md) | 4 | 1,000 | 1 | 188 | 27 |
| [Drogon](Drogon/README.md) | 10 | 95 | 50 | 136 | 17 |

## Getting started

Use a Python environment with the packages below. The two cases are independent. From the repository root:

```bash
python -m pip install -r requirements.txt
python 2D/prepare_inputs.py
python Drogon/prepare_inputs.py
```

Each input check writes to the corresponding local `generated/` directory. Follow the case README for the remaining scripts. In Spyder, use a fresh kernel when switching cases. Keep the filenames unchanged.

| Step | Purpose |
| --- | --- |
| 01 | Train separate RAEs for conditioning and pooled RAEs for prior comparison |
| 02 | Condition the ensembles on the full reference history |
| 03 | Predict withheld time blocks, rank models and calculate stacking weights |
| 04 | Compare prior ensembles using the Wasserstein distance |
| 05 | Assess sensitivity to representation, profile length and other settings |
| 06 | Generate figures locally |

Use smoke mode to check execution, not to interpret model rankings. For scientific runs, use `train` in step 01, followed by `run` for steps 02–06 in 2D or `full` in Drogon. See each case README for CLI options or in-script settings. Training and repeated permutations can be computationally expensive. Numerical results may vary across software and hardware environments.

## Scope and provenance

The starting point is simulated rate data, not reservoir decks. The 2D observation file contains 135 oil and 53 water measurements selected before packaging. Drogon uses 950 iteration-zero prior responses and 50 separate noise-free simulations. A fixed reference history for full conditioning is distinct from the histories generated for cross-validation.

No trained networks, ERT posterior ensembles, or precomputed scientific results are distributed. The scripts do not rerun geological history matching or reproduce figures requiring its posterior outputs. See DATA_NOTICE.md for the licenses of the code and the data. The Drogon production responses are derived from Equinor's Drogon benchmark and are distributed under CC BY-SA 4.0 with attribution to Equinor.

SHA256SUMS records the distributed input files. Generated outputs and Python caches are excluded from version control.
