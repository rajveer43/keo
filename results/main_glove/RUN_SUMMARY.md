# Phase 7 Track A: run summary (GloVe-100, CPU, Apple M4)

**Status: PARTIAL, preliminary (3 seeds).** Tiers A and B are complete. Tiers C and D and seeds 3-9 were **not run**.
This file reports data and facts only. It makes no research conclusions.

## 1. What ran

| Tier | Scope | Seeds | Cells planned | ok | failed |
|---|---|---|---|---|---|
| A | n = full (1,183,514), k = 16,384 | 0, 1, 2 | 84 | 84 | 0 |
| B | n = full, k in {4,096, 32,768} | 0, 1, 2 | 168 | 168 | 0 |
| C | n in {300k, 1M}, all valid k | | 504 | **not run** | |
| D | n = 100k, k = 4,096 | | 84 | **not run** | |

Total stored: 252 ok, 0 failed. The full grid in `configs/experiments/main_glove.yaml` plans 840 cells (150 units); 588 are not run.
Also not run: the Lloyd "converged" budget, seeds 3-9, and official-backend Lloyd at budgets other than 25 (design choice, see section 5).

### Commands (from the repo root, `.venv`)
```
uv run keo run main_glove_tierA          # Tier A (launched via scripts/run_main_glove.sh together with Tier B)
uv run keo run main_glove_tierB          # Tier B (stopped manually once, resumed; see section 6)
uv run keo figures main_glove --theme both
```
Launched in the background with `caffeinate -dims`, one benchmark process at a time. Results: `results/main_glove/` (rows/ is git-ignored).
The tier files all use `name: main_glove`, so cells go to one store and cell ids (content hashes) are shared across tiers.
Each tier file has its own `config_hash` in the rows (2 values in the data). `config.json` and `skipped.json` in the result directory reflect the last run only.

## 2. Environment
Apple M4 (10 logical CPUs, torch threads recorded = 4), macOS 26.6.2 arm64, 24 GB RAM, CPU only (`device=cpu`, no CUDA).
Python 3.12.9, torch 2.15.0, numpy 2.5.5, faiss-cpu 1.16.0, scikit-learn 1.9.1, keo 0.1.4, git sha `ea531a1` (clean tree at launch).
Laptop timings: background apps (Chrome, Devin helpers) were open at low load; thermals were not controlled.

## 3. Skipped / excluded (with reasons)
- **Official o-means (`official_omeans`): skipped in every tier**, 7 budgets x 3 seeds = 21 cells per (n, k), 63 cells in Tiers A+B. Reason (from `skipped.json`): `faiss.contrib.o_means` is not in the installed faiss 1.16.0 (it lives in the authors' fork, no public URL found) and needs CUDA.
- Also unavailable on this machine but not in the grid: `faiss_lloyd_gpu`, `flash_kmeans`.
- **n/k exclusions (min 8 points per cluster):** n = 100,000 with k = 16,384 and k = 32,768 (n/k = 6.1 and 3.1) are excluded. Every other (n, k) pair in the grid is valid.
- **o-means parameters:** library defaults, not tuned. nlist/nprobe by k: k = 4,096 -> 32/16, k = 16,384 -> 128/16, k = 32,768 -> 256/24. No cell is degenerate (nprobe < nlist always). **k = 4,096 is a weak approximation**: nominal 50.8 % of an exact search (measured 53-62 % of exact comparisons), so o-means there is not comparable to its k >= 16,384 behaviour. Nominal fractions are 13.3 % (k = 16,384) and 10.2 % (k = 32,768).

## 4. Sanity checks
| Check | Result |
|---|---|
| Schema valid; backend, device, hardware, library versions, seed, config hash present in all rows | pass (252/252) |
| No NaN MSE in ok rows | pass |
| Reference Lloyd@25 relative MSE exactly 0 for every seed | pass (max abs 0.0, 9 rows) |
| Seeds differ | pass (Lloyd@25 test MSE spread across seeds is non-zero, e.g. 0.5788-0.5793 at k = 16,384) |
| **Phase 2 gate:** reference vs faiss Lloyd@25 test MSE within ~0.1 % | **pass** (max abs 0.010 %, 9 pairs) |
| **Phase 5 gate:** reference vs official e-means within ~0.5 % at the same T | **FAIL at fractional T** (see below) |
| Dead clusters / imbalance sane | see caveat 8.2 (measured on a 200k subset) |
| Rerun is a no-op | pass (Tier A: 84/84 resumed, Tier B: 168/168 resumed, 252 rows before and after) |

### Phase 5 gate detail
Test MSE of the reference e-means (recipe=official) vs the official implementation, same init and seed, median over 3 seeds:
- **Integer T (1, 2, 3, 5, 8):** within 0.26 % for every individual seed, as in earlier parity checks.
- **Fractional T (1.5, 12.8):** k = 32,768: T = 1.5 -> official lower by 0.63 %, T = 12.8 -> 0.94 % (train MSE 0.95 % and 1.46 %). k = 16,384: T = 1.5 -> 0.26 %, T = 12.8 -> 0.40 %. k = 4,096 stays within 0.12 %. Largest single-seed value: 1.01 %.
- Standalone check (not stored in the results, n = 300k, k = 16,384, 2 seeds, same init): T = 1.5 -> reference worse by +1.23 % / +1.27 %; T = 12.8 -> +1.48 % / +1.42 %; T = 2 -> +0.23 % / +0.01 %; T = 13 -> +0.29 % / +0.35 % test (+1.15-1.17 % train; reference 52 updates vs official 65 because remainder rows are dropped, A2/A52).
- **Likely cause (from reading the code, not isolated by an experiment):** the official schedule for fractional T is `[n]*(floor(T)-1) + [round(frac*n)] + [n]`, so its closing pass is always one full epoch. The reference runs `floor(T*floor(n/B))` sequential updates and its closing "last-epoch" window straddles shuffled passes (A1, A4). Logged as A56. Not fixed (no behaviour changes in this run).
- **Second, independent contributor (visible in the table):** the reference drops the `n mod B` remainder rows of every epoch (A2), so its measured `assign_passes` is below the nominal T when B is large: reference e-means at T = 12.8, k = 16,384 performs 11.3 passes' worth of rows, not 12.8 (official: exactly 12.8). It is a documented difference, but it means "T = 12.8" is not the same amount of data for the two backends.
- **Consequence in the data:** reference e-means and o-means curves are **not monotone in T** at k = 16,384 and 32,768 (e.g. reference e-means k = 32,768: -1.36 % at T = 8, -0.58 % at T = 12.8; official: -1.33 % then -1.51 %). Treat the reference T = 1.5 and T = 12.8 points as affected by the schedule difference. Official e-means curves are monotone.

### Comparison with the exploratory numbers (n = 300k, k = 16,384; here n = 1.18M, k = 16,384)
- o-means ops fraction of a Lloyd pass: 0.131 (T = 1), 0.155 (T = 3) here vs 0.12-0.16 there: consistent. Missed-nearest: 4.6 % (T = 1) falling to 2.6 % (T = 3) vs 3-5 % there: consistent.
- e-means vs Lloyd@25 (relative test MSE, median): T = 2 -0.12 %, T = 3 -0.59 %, T = 5 -0.75 %, T = 8 -1.11 % here vs -0.59 %, -0.77 %, -0.99 % at T = 2, 3, 5 there. **At full n the e-means gain at a given T is smaller (about 0.5 points at T = 2).** Not investigated; n/k is 72 here vs 18 there. This is a different operating point, not evidence of a bug.
- Lloyd@25 test MSE: 0.5788-0.5793 here vs 0.6074 there (different n; not comparable).

## 5. Results (3 seeds: median and IQR over seeds; n = 3 is preliminary, no significance tests)
Every row is n = 1,183,514 (full train). "rel vs L25" is relative test MSE vs the reference-backend Lloyd@25 of the same seed (negative = lower MSE). "ops/Lloyd-pass" = distance computations / (n x k), including o-means index maintenance. Fit time is within-backend only (reference and official are different software; never compare across them). Lloyd reference fit time is the snapshot time within a single 25-iteration run. With 3 seeds an IQR is an interpolation of 3 points.
Dead / imbalance are measured on a fixed 200k-row subset of the training set (see 8.2): the columns marked * are not comparable across k.
Official Lloyd was run at budget 25 only; official o-means was not run.

| k | algo | backend | budget | test MSE med [IQR] | rel vs L25 % med [IQR] | ops/Lloyd-pass | fit s med [IQR] | dead* | imbal* |
|---|---|---|---|---|---|---|---|---|---|
| 4096 | emeans | official | 1 | 0.61261 [0.61250, 0.61264] | +0.804 [+0.796, +0.813] | 1.000 | 4.6 [4.5, 4.6] | 12 | 1.189 |
| 4096 | emeans | official | 1.5 | 0.60939 [0.60908, 0.60957] | +0.295 [+0.238, +0.315] | 1.500 | 6.6 [6.6, 6.7] | 12 | 1.181 |
| 4096 | emeans | official | 2 | 0.60777 [0.60726, 0.60815] | +0.028 [-0.062, +0.080] | 2.000 | 8.9 [8.8, 9.0] | 11 | 1.175 |
| 4096 | emeans | official | 3 | 0.60622 [0.60586, 0.60625] | -0.238 [-0.297, -0.233] | 3.000 | 13.3 [13.2, 13.5] | 11 | 1.164 |
| 4096 | emeans | official | 5 | 0.60522 [0.60506, 0.60525] | -0.412 [-0.434, -0.397] | 5.000 | 22.1 [21.9, 22.6] | 8 | 1.154 |
| 4096 | emeans | official | 8 | 0.60440 [0.60433, 0.60478] | -0.538 [-0.554, -0.470] | 8.000 | 35.0 [34.9, 36.7] | 11 | 1.144 |
| 4096 | emeans | official | 12.8 | 0.60398 [0.60386, 0.60406] | -0.608 [-0.632, -0.588] | 12.800 | 56.5 [55.9, 58.7] | 11 | 1.147 |
| 4096 | emeans | reference | 1 | 0.61309 [0.61300, 0.61328] | +0.903 [+0.883, +0.925] | 0.997 | 2.4 [2.4, 2.5] | 13 | 1.196 |
| 4096 | emeans | reference | 1.5 | 0.60966 [0.60956, 0.60978] | +0.327 [+0.307, +0.352] | 1.495 | 4.6 [4.6, 4.7] | 13 | 1.181 |
| 4096 | emeans | reference | 2 | 0.60721 [0.60703, 0.60732] | -0.064 [-0.099, -0.056] | 1.993 | 6.0 [5.9, 6.1] | 12 | 1.170 |
| 4096 | emeans | reference | 3 | 0.60652 [0.60648, 0.60655] | -0.190 [-0.200, -0.180] | 2.990 | 9.2 [8.9, 9.3] | 14 | 1.165 |
| 4096 | emeans | reference | 5 | 0.60502 [0.60500, 0.60528] | -0.431 [-0.438, -0.391] | 4.984 | 15.4 [14.9, 16.1] | 10 | 1.155 |
| 4096 | emeans | reference | 8 | 0.60496 [0.60476, 0.60520] | -0.446 [-0.484, -0.401] | 7.974 | 24.6 [23.7, 25.1] | 12 | 1.151 |
| 4096 | emeans | reference | 12.8 | 0.60433 [0.60426, 0.60433] | -0.557 [-0.564, -0.548] | 12.736 | 39.2 [37.9, 39.6] | 11 | 1.144 |
| 4096 | lloyd | official | 25 | 0.60766 [0.60764, 0.60766] | -0.010 [-0.010, -0.000] | 25.000 | 91.5 [91.0, 92.1] | 7 | 1.164 |
| 4096 | lloyd | reference | 1 | 0.64353 [0.64320, 0.64387] | +5.901 [+5.852, +5.952] | 1.000 | 3.2 [3.0, 3.2] | 97 | 1.542 |
| 4096 | lloyd | reference | 2 | 0.62647 [0.62628, 0.62711] | +3.093 [+3.069, +3.195] | 2.000 | 6.2 [6.0, 6.4] | 35 | 1.365 |
| 4096 | lloyd | reference | 3 | 0.61988 [0.61981, 0.62028] | +2.009 [+2.003, +2.070] | 3.000 | 9.2 [8.9, 9.5] | 16 | 1.288 |
| 4096 | lloyd | reference | 5 | 0.61467 [0.61435, 0.61480] | +1.152 [+1.104, +1.169] | 5.000 | 15.2 [14.7, 15.7] | 7 | 1.229 |
| 4096 | lloyd | reference | 10 | 0.61021 [0.61003, 0.61035] | +0.410 [+0.389, +0.437] | 10.000 | 30.2 [29.2, 30.9] | 5 | 1.186 |
| 4096 | lloyd | reference | 25 | 0.60768 [0.60764, 0.60770] | +0.000 [+0.000, +0.000] | 25.000 | 75.1 [73.1, 77.0] | 9 | 1.164 |
| 4096 | omeans | reference | 1 | 0.61132 [0.61127, 0.61139] | +0.597 [+0.595, +0.609] | 0.534 | 3.8 [3.8, 4.1] | 4 | 1.182 |
| 4096 | omeans | reference | 1.5 | 0.60931 [0.60928, 0.60964] | +0.281 [+0.271, +0.326] | 0.805 | 6.0 [5.9, 6.7] | 8 | 1.172 |
| 4096 | omeans | reference | 2 | 0.60746 [0.60741, 0.60753] | -0.024 [-0.038, -0.021] | 1.124 | 7.7 [7.6, 8.5] | 14 | 1.174 |
| 4096 | omeans | reference | 3 | 0.60618 [0.60600, 0.60665] | -0.235 [-0.269, -0.167] | 1.758 | 13.0 [12.1, 13.4] | 12 | 1.159 |
| 4096 | omeans | reference | 5 | 0.60533 [0.60529, 0.60545] | -0.374 [-0.390, -0.360] | 3.039 | 21.0 [20.0, 21.4] | 12 | 1.157 |
| 4096 | omeans | reference | 8 | 0.60495 [0.60488, 0.60496] | -0.455 [-0.457, -0.451] | 4.934 | 31.7 [30.8, 32.5] | 11 | 1.146 |
| 4096 | omeans | reference | 12.8 | 0.60417 [0.60414, 0.60445] | -0.577 [-0.586, -0.525] | 7.942 | 54.6 [51.6, 55.1] | 8 | 1.144 |
| 16384 | emeans | official | 1 | 0.58499 [0.58478, 0.58523] | +1.062 [+0.985, +1.096] | 1.000 | 15.5 [15.5, 16.0] | 6686 | 1.360 |
| 16384 | emeans | official | 1.5 | 0.57991 [0.57989, 0.58006] | +0.178 [+0.142, +0.200] | 1.500 | 23.6 [23.3, 23.8] | 6715 | 1.367 |
| 16384 | emeans | official | 2 | 0.57812 [0.57774, 0.57839] | -0.206 [-0.231, -0.126] | 2.000 | 30.9 [30.8, 32.0] | 6642 | 1.355 |
| 16384 | emeans | official | 3 | 0.57587 [0.57554, 0.57591] | -0.594 [-0.611, -0.553] | 3.000 | 46.0 [45.7, 48.3] | 6460 | 1.321 |
| 16384 | emeans | official | 5 | 0.57380 [0.57373, 0.57409] | -0.886 [-0.891, -0.868] | 5.000 | 78.1 [76.6, 79.1] | 6280 | 1.292 |
| 16384 | emeans | official | 8 | 0.57286 [0.57281, 0.57304] | -1.047 [-1.089, -1.009] | 8.000 | 121.9 [121.8, 123.5] | 6207 | 1.283 |
| 16384 | emeans | official | 12.8 | 0.57260 [0.57241, 0.57265] | -1.078 [-1.151, -1.077] | 12.800 | 195.1 [195.0, 206.3] | 5976 | 1.257 |
| 16384 | emeans | reference | 1 | 0.58496 [0.58483, 0.58511] | +0.999 [+0.987, +1.054] | 0.997 | 8.9 [8.8, 10.8] | 6710 | 1.361 |
| 16384 | emeans | reference | 1.5 | 0.58173 [0.58121, 0.58174] | +0.485 [+0.362, +0.494] | 1.495 | 13.3 [13.2, 16.1] | 6744 | 1.371 |
| 16384 | emeans | reference | 2 | 0.57817 [0.57798, 0.57826] | -0.116 [-0.190, -0.107] | 1.993 | 17.8 [17.5, 21.7] | 6641 | 1.352 |
| 16384 | emeans | reference | 3 | 0.57576 [0.57560, 0.57581] | -0.587 [-0.600, -0.559] | 2.990 | 28.5 [27.0, 33.3] | 6459 | 1.317 |
| 16384 | emeans | reference | 5 | 0.57449 [0.57405, 0.57485] | -0.751 [-0.867, -0.696] | 4.984 | 52.8 [48.0, 61.3] | 6225 | 1.286 |
| 16384 | emeans | reference | 8 | 0.57286 [0.57261, 0.57353] | -1.113 [-1.116, -0.965] | 7.974 | 92.0 [83.2, 99.2] | 6156 | 1.279 |
| 16384 | emeans | reference | 12.8 | 0.57494 [0.57468, 0.57498] | -0.754 [-0.758, -0.713] | 11.296 | 130.1 [122.8, 138.1] | 6009 | 1.258 |
| 16384 | lloyd | official | 25 | 0.57894 [0.57889, 0.57912] | -0.002 [-0.002, +0.001] | 25.000 | 368.8 [367.2, 369.2] | 6760 | 1.383 |
| 16384 | lloyd | reference | 1 | 0.60530 [0.60518, 0.60545] | +4.529 [+4.508, +4.568] | 1.000 | 10.4 [9.5, 11.5] | 8107 | 1.716 |
| 16384 | lloyd | reference | 2 | 0.59161 [0.59138, 0.59188] | +2.126 [+2.125, +2.205] | 2.000 | 20.5 [18.8, 22.9] | 7601 | 1.556 |
| 16384 | lloyd | reference | 3 | 0.58689 [0.58664, 0.58715] | +1.309 [+1.307, +1.388] | 3.000 | 31.2 [28.5, 34.5] | 7342 | 1.492 |
| 16384 | lloyd | reference | 5 | 0.58313 [0.58311, 0.58338] | +0.734 [+0.697, +0.772] | 5.000 | 53.0 [47.9, 58.1] | 7102 | 1.436 |
| 16384 | lloyd | reference | 10 | 0.58052 [0.58047, 0.58062] | +0.274 [+0.259, +0.274] | 10.000 | 106.2 [95.6, 116.4] | 6882 | 1.398 |
| 16384 | lloyd | reference | 25 | 0.57892 [0.57888, 0.57912] | +0.000 [+0.000, +0.000] | 25.000 | 265.8 [239.3, 291.2] | 6757 | 1.381 |
| 16384 | omeans | reference | 1 | 0.58304 [0.58300, 0.58338] | +0.711 [+0.677, +0.769] | 0.132 | 4.2 [4.1, 4.6] | 6543 | 1.332 |
| 16384 | omeans | reference | 1.5 | 0.58031 [0.58028, 0.58053] | +0.242 [+0.208, +0.278] | 0.198 | 6.1 [6.0, 6.9] | 6550 | 1.323 |
| 16384 | omeans | reference | 2 | 0.57807 [0.57804, 0.57810] | -0.136 [-0.180, -0.135] | 0.295 | 8.4 [8.1, 9.5] | 6542 | 1.334 |
| 16384 | omeans | reference | 3 | 0.57586 [0.57573, 0.57619] | -0.515 [-0.578, -0.466] | 0.469 | 13.2 [12.6, 14.8] | 6448 | 1.309 |
| 16384 | omeans | reference | 5 | 0.57394 [0.57394, 0.57397] | -0.862 [-0.889, -0.855] | 0.838 | 22.0 [21.9, 24.9] | 6209 | 1.285 |
| 16384 | omeans | reference | 8 | 0.57302 [0.57292, 0.57317] | -1.039 [-1.062, -1.005] | 1.401 | 41.0 [37.9, 42.9] | 6164 | 1.276 |
| 16384 | omeans | reference | 12.8 | 0.57493 [0.57490, 0.57495] | -0.702 [-0.725, -0.689] | 2.020 | 57.5 [56.9, 63.4] | 6034 | 1.258 |
| 32768 | emeans | official | 1 | 0.57476 [0.57411, 0.57488] | +0.993 [+0.849, +1.021] | 1.000 | 29.6 [29.6, 29.6] | 26061 | 1.559 |
| 32768 | emeans | official | 1.5 | 0.56869 [0.56857, 0.56887] | -0.053 [-0.114, -0.035] | 1.500 | 45.2 [44.7, 47.0] | 26140 | 1.542 |
| 32768 | emeans | official | 2 | 0.56606 [0.56600, 0.56615] | -0.548 [-0.582, -0.514] | 2.000 | 59.6 [59.0, 63.1] | 26245 | 1.510 |
| 32768 | emeans | official | 3 | 0.56411 [0.56410, 0.56420] | -0.905 [-0.915, -0.864] | 3.000 | 89.1 [88.4, 95.4] | 26359 | 1.495 |
| 32768 | emeans | official | 5 | 0.56289 [0.56264, 0.56310] | -1.150 [-1.187, -1.057] | 5.000 | 147.1 [146.5, 165.7] | 26428 | 1.480 |
| 32768 | emeans | official | 8 | 0.56126 [0.56124, 0.56164] | -1.334 [-1.384, -1.312] | 8.000 | 239.5 [236.4, 251.1] | 26472 | 1.467 |
| 32768 | emeans | official | 12.8 | 0.56043 [0.56039, 0.56060] | -1.505 [-1.544, -1.495] | 12.800 | 379.0 [377.2, 395.0] | 26536 | 1.448 |
| 32768 | emeans | reference | 1 | 0.57459 [0.57434, 0.57472] | +0.951 [+0.893, +0.985] | 0.997 | 17.7 [17.6, 20.5] | 26108 | 1.559 |
| 32768 | emeans | reference | 1.5 | 0.57261 [0.57223, 0.57264] | +0.583 [+0.504, +0.627] | 1.495 | 26.5 [26.3, 30.6] | 26138 | 1.543 |
| 32768 | emeans | reference | 2 | 0.56668 [0.56660, 0.56669] | -0.469 [-0.490, -0.419] | 1.993 | 35.2 [35.0, 40.5] | 26206 | 1.511 |
| 32768 | emeans | reference | 3 | 0.56465 [0.56459, 0.56467] | -0.825 [-0.830, -0.788] | 2.990 | 56.7 [54.1, 65.0] | 26374 | 1.495 |
| 32768 | emeans | reference | 5 | 0.56348 [0.56322, 0.56366] | -1.026 [-1.036, -0.997] | 4.984 | 107.8 [97.9, 114.8] | 26477 | 1.470 |
| 32768 | emeans | reference | 8 | 0.56122 [0.56115, 0.56168] | -1.358 [-1.393, -1.319] | 7.974 | 179.2 [169.4, 186.1] | 26474 | 1.459 |
| 32768 | emeans | reference | 12.8 | 0.56567 [0.56529, 0.56590] | -0.583 [-0.682, -0.566] | 11.296 | 250.4 [250.0, 263.0] | 26528 | 1.452 |
| 32768 | lloyd | official | 25 | 0.56936 [0.56909, 0.56937] | +0.002 [-0.004, +0.002] | 25.000 | 714.7 [709.6, 717.1] | 26158 | 1.625 |
| 32768 | lloyd | reference | 1 | 0.58806 [0.58797, 0.58821] | +3.337 [+3.304, +3.345] | 1.000 | 22.1 [19.6, 22.5] | 26296 | 1.877 |
| 32768 | lloyd | reference | 2 | 0.57776 [0.57747, 0.57777] | +1.474 [+1.470, +1.475] | 2.000 | 44.3 [39.2, 44.9] | 26223 | 1.750 |
| 32768 | lloyd | reference | 3 | 0.57409 [0.57391, 0.57435] | +0.867 [+0.850, +0.888] | 3.000 | 66.5 [58.8, 67.4] | 26160 | 1.703 |
| 32768 | lloyd | reference | 5 | 0.57141 [0.57135, 0.57171] | +0.438 [+0.399, +0.445] | 5.000 | 111.4 [98.4, 112.5] | 26170 | 1.663 |
| 32768 | lloyd | reference | 10 | 0.56988 [0.56964, 0.56996] | +0.106 [+0.099, +0.107] | 10.000 | 222.8 [196.7, 227.9] | 26150 | 1.634 |
| 32768 | lloyd | reference | 25 | 0.56935 [0.56907, 0.56939] | +0.000 [+0.000, +0.000] | 25.000 | 560.1 [493.3, 587.4] | 26139 | 1.626 |
| 32768 | omeans | reference | 1 | 0.57185 [0.57155, 0.57204] | +0.439 [+0.379, +0.521] | 0.099 | 6.6 [6.4, 7.0] | 26415 | 1.493 |
| 32768 | omeans | reference | 1.5 | 0.56921 [0.56881, 0.56949] | -0.040 [-0.102, +0.065] | 0.148 | 9.5 [9.4, 10.2] | 26453 | 1.483 |
| 32768 | omeans | reference | 2 | 0.56683 [0.56670, 0.56727] | -0.391 [-0.425, -0.339] | 0.223 | 12.6 [12.5, 13.7] | 26307 | 1.501 |
| 32768 | omeans | reference | 3 | 0.56493 [0.56427, 0.56511] | -0.791 [-0.852, -0.753] | 0.365 | 19.4 [19.2, 20.9] | 26469 | 1.480 |
| 32768 | omeans | reference | 5 | 0.56322 [0.56320, 0.56360] | -1.077 [-1.087, -0.961] | 0.665 | 33.6 [33.0, 36.1] | 26512 | 1.465 |
| 32768 | omeans | reference | 8 | 0.56257 [0.56211, 0.56277] | -1.122 [-1.244, -1.108] | 1.084 | 52.3 [52.0, 57.1] | 26528 | 1.452 |
| 32768 | omeans | reference | 12.8 | 0.56527 [0.56472, 0.56559] | -0.731 [-0.772, -0.668] | 1.590 | 75.5 [74.5, 82.8] | 26560 | 1.446 |

(Same data as `results/main_glove/tables/results_table.csv`; per-figure data in `results/main_glove/figures/*.csv`.)

### Matching Lloyd@25 (from the data only, linear interpolation of relative test MSE between budget points; median [min-max] over 3 seeds)
| k | e-means ref: epochs | e-means official: epochs | o-means ref: epochs | e-means ref: ops | o-means ref: ops | o-means ops / e-means ops |
|---|---|---|---|---|---|---|
| 4096 | 1.93 [1.85–1.93] | 2.11 [1.77–2.36] | 1.96 [1.92–1.98] | 1.92 [1.85–1.92] | 1.10 [1.06–1.14] | 0.57 |
| 16384 | 1.91 [1.74–1.92] | 1.71 [1.67–1.91] | 1.82 [1.72–1.85] | 1.90 [1.73–1.91] | 0.26 [0.24–0.27] | 0.14 |
| 32768 | 1.78 [1.73–1.82] | 1.47 [1.40–1.49] | 1.44 [1.36–1.65] | 1.77 [1.72–1.82] | 0.14 [0.13–0.17] | 0.08 |

"Epochs" is the budget at which relative test MSE crosses 0; "ops" is distance computations in units of one full Lloyd assignment pass. Reference backend counts for o-means vs e-means, official backend for the e-means official column. Ops are not wall-clock: o-means CPU wall-clock is not representative (it is a GPU algorithm). The interpolation uses the T = 1.5 point, which is affected by the schedule difference; the version restricted to integer T is in `results/main_glove/tables/epochs_to_match_lloyd25.csv` (`grid` column; e.g. k = 32,768 e-means reference 1.65 vs 1.78).

## 6. Wall-clock
| Tier | Wall-clock | Sum of unit times |
|---|---|---|
| A | 86.6 min (09:49:35Z - 11:16:10Z, 2026-11-25) | 1.44 h |
| B | segment 1: 11:16:10Z to about 13:40Z; manually stopped; segment 2: resumed 2026-11-26 09:17 local, finished 10:13 local (56 min) | 3.24 h |

Tier B was stopped once on request and resumed about 14 hours later; the unit in flight at the stop (k = 32,768, seed 1, reference o-means) was discarded and rerun from its start. Stored timings are per fit and do not include the lost partial unit. Rows from the two segments can be told apart only by `timestamp_utc`. Total unit compute for A+B is about 4.7 h.
Measured cost was about 14 % above the micro-benchmark estimate for Tier A and about 14 % for Tier B (estimated 2.84 h, measured 3.24 h). Cost did not scale exactly with n x k: a k = 32,768 seed unit set took about 60 minutes, k = 4,096 took more than a quarter of k = 16,384. The Tier C estimate from the micro-benchmark (about 4.5 h for 300k + 1M) should be scaled up accordingly, to about 5 h.

## 7. Figures
`results/main_glove/figures/`: convergence, efficiency, wallclock, train_vs_test, omeans_cost, parity (PNG light, `_dark.png`, and one CSV per figure shared by both themes). Backend and "our code" vs "authors' code" are labelled; wallclock keeps the two backends in separate rows.
Caveats: the generated figure titles pool across panels and are not true in every panel. "e-means and o-means need 1.5 passes" does not hold for reference e-means at k = 32,768 (+0.58 % at 1.5 passes); "o-means does about 16 % of the work e-means does" is about 55-62 % at k = 4,096. Use the CSV twins and the tables above. Parity x-axis labels overlap (cosmetic).

## 8. Caveats and suspicious items
1. **Fractional-T parity gap** (section 4, A56). The Phase 5 gate (0.5 %) is exceeded at T = 1.5 and 12.8.
2. **Train-side statistics use a 200k subset** (`train_eval_subset = 200000`, seed 1; A57). At k = 32,768 that is about 6 points per cluster, so "dead" (< 10 points) and "empty" counts are dominated by sampling (e.g. about 26,000 "dead" of 32,768 for Lloyd@25, which is not a property of the clustering) and the imbalance factor is biased upward by about k/n_subset (0.02, 0.08, 0.16 for k = 4,096, 16,384, 32,768). Test and validation MSE use the full test/val sets and are unaffected. Train MSE is the mean over the same 200k subset.
3. e-means gain over Lloyd@25 at a given T is smaller at full n than in the n = 300k exploratory run (section 4); not investigated.
4. Official-backend wall-clock is for faiss on CPU (isolated worker process); not comparable with the reference backend.

## 9. What this does NOT show
- **CPU only** (Apple M4, torch/faiss CPU). Nothing here says anything about GPU speed (e-means H100 claims, o-means GPU kernels, comparisons with Flash-KMeans).
- **o-means is our reconstruction** from the project page; the authors' o-means was not run (unavailable here). Differences from the original are possible.
- **3 seeds**: preliminary. No significance tests. The spec target is 10 seeds.
- **GloVe-100 only**, one dataset, three k values at full n, one n only (Tiers C-D not run, so no n-scaling).
- Reference e-means/o-means at fractional epochs (1.5, 12.8) differ from the official schedule (A56).
- Train-side diagnostics are subset-based (8.2).
- Official Lloyd only at 25 iterations; "converged" Lloyd not run; no ablations; no hyper-parameter tuning of o-means.

## 10. Extend later
Add seeds 3-9 by editing `seeds` in the tier files (or `main_glove.yaml`); finished cells resume. Run Tier C/D with `keo run main_glove_tierC` / `main_glove_tierD`. Keep `train_eval_subset` unchanged (it is not part of the cell id).
