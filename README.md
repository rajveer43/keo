# KEO

<p align="center">
  <img src="https://raw.githubusercontent.com/rajveer43/keo/main/assets/logo.svg" alt="KEO logo" width="360">
</p>

<p align="center">
  <a href="https://pypi.org/project/keo/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/keo?logo=pypi&logoColor=white"></a>
  <a href="https://pypi.org/project/keo/"><img alt="Monthly downloads" src="https://img.shields.io/pypi/dm/keo?logo=pypi&logoColor=white"></a>
  <a href="https://pypi.org/project/keo/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/keo?logo=python&logoColor=white"></a>
  <a href="https://github.com/rajveer43/keo/actions/workflows/ci.yml"><img alt="Tests" src="https://github.com/rajveer43/keo/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/rajveer43/keo/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/pypi/l/keo"></a>
  <a href="https://doi.org/10.5281/zenodo.24273473"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.24273473.svg"></a>
  <a href="https://rajveer43.github.io/keo/"><img alt="Website" src="https://img.shields.io/badge/website-rajveer43.github.io%2Fkeo-1a5fb4?logo=githubpages&logoColor=white"></a>
  <img alt="Developed on Apple Silicon" src="https://img.shields.io/badge/developed%20on-Apple%20Silicon-lightgrey?logo=apple&logoColor=white">
</p>

**A reproducible evaluation of k-means, e-means, and o-means on independent datasets.**

KEO is an experimental benchmarking framework for evaluating three large-scale clustering algorithms under a unified experimental protocol. It provides consistent implementations, evaluation metrics, experiment tracking, and result generation to investigate whether the performance improvements reported by recent e-means and o-means research generalize to datasets outside their original evaluations.

The goal is not to establish another leaderboard, but to conduct a controlled and reproducible investigation of algorithmic performance, computational cost, and practical limitations.

## Research motivation

Recent work has proposed improvements to traditional k-means clustering:

- **k-means:** The classical Lloyd algorithm, serving as the baseline.
- **e-means:** A mini-batch approach using exponential moving average updates and adaptive optimization strategies, reported to achieve comparable clustering quality in substantially fewer epochs.
- **o-means:** An extension of e-means that uses an inverted-file index over centroids to reduce assignment costs as the number of clusters increases.

KEO evaluates these approaches using the same datasets, initialization, evaluation metrics, and experiment-tracking infrastructure.

| Algorithm | Approach | Reference |
|---|---|---|
| **K — k-means** | Lloyd's algorithm with exact assignment and centroid updates. | Lloyd (1982) |
| **E — e-means** | Mini-batch k-means with EMA updates, cosine step scheduling, scaling laws, and dead-cluster revival. | Bessa et al. (2026) |
| **O — o-means** | e-means with a two-level inverted-file index over centroids to reduce assignment comparisons. | Bajaj, Nupur, Garg (2026) |

## Research question

The central research question is:

**Do the reported improvements of e-means and o-means generalize to datasets that were not used to develop or tune these algorithms?**

Specifically, KEO investigates:

- Whether e-means can achieve k-means-level clustering quality in approximately 1.4–2.6 epochs.
- Whether o-means reduces assignment costs as the number of clusters increases.
- How clustering quality, computational cost, and cluster stability change across experimental configurations.
- Under what conditions these algorithms fail to deliver their expected improvements.

## Datasets

KEO evaluates four embedding datasets from [ANN-Benchmarks](https://ann-benchmarks.com/) and five physics datasets: HIGGS, the photon and pion showers of CaloChallenge 2022 Dataset 1, the Quark-Gluon jets, and the Top Quark Tagging jets. None of them appears in the evaluation dataset lists of the e-means or o-means papers, based on the papers and project materials examined for this study. The physics datasets are reported separately from the embedding datasets (see below).

| Dataset | Config name | Vectors (after cleaning) | Dimensions | Evaluation queries (val / test) | Preprocessing | Source file |
|---|---|---|---|---|---|---|
| GloVe-100 | `glove100` | 1,183,514 | 100 | 5,000 / 5,000 | L2 normalization | `glove-100-angular` |
| NYTimes-256 | `nytimes256` | 289,761 | 256 | 3,794 / 3,794 | L2 normalization | `nytimes-256-angular` |
| Fashion-MNIST | `fashionmnist784` | 60,000 | 784 | 5,000 / 5,000 | none (Euclidean) | `fashion-mnist-784-euclidean` |
| GIST-960 | `gist960` | 1,000,000 | 960 | 492 / 491 | none (Euclidean) | `gist-960-euclidean` |

Notes:

- GloVe-100 is the primary dataset and was run first, at three values of k (4,096 / 16,384 / 32,768). The other three were run afterwards with the same protocol: NYTimes-256 at k = 4,096 and 16,384, Fashion-MNIST at k = 2,048 and GIST-960 at k = 4,096.
- Held-out queries are deduplicated against the training set, then split into validation and test halves with a fixed seed. NYTimes-256 lost 239 all-zero training vectors and 2,384 of its 10,000 queries this way; GIST-960 has only 1,000 queries, so its test set is small.
- Last.fm (`lastfm-64-dot`) was considered and dropped: its ANN-Benchmarks file has a padding column that turns dot-product search into a Euclidean problem, so L2 k-means would measure the padding.
- Each dataset is downloaded automatically and verified using a SHA-256 checksum recorded on the first download (ANN-Benchmarks publishes none).
- Particle-physics and other tabular datasets (CSV, Parquet, plain HDF5 arrays) can be converted with `python scripts/convert_physics_dataset.py SOURCE --out data/<name>/<name>.hdf5`. The converter does a seeded train/test split and pads or truncates variable-length jets to a fixed width. A dataset YAML with `source.type: local` and `standardize: true` then z-scores each feature using the training rows only. These are feature vectors, not embeddings, so their results are reported separately (`docs/ASSUMPTIONS.md` A59, A60).
- **HIGGS** (`higgs28`): 10,978,000 simulated collision events with 28 features, z-scored, k = 4,096. It comes from the OpenML copy of the UCI file (the UCI server cannot resume downloads). Build it with `curl -LO https://data.openml.org/datasets/0004/45570/dataset_45570.pq`, then `python scripts/convert_physics_dataset.py dataset_45570.pq --out data/higgs28/higgs28.hdf5 --exclude Target --test-fraction 0.002 --seed 0`, then `keo run bench_higgs28`. The converted file's SHA-256 is pinned in `configs/datasets/higgs28.yaml`; two builds from different folders give identical bytes.
- **CaloChallenge 2022 Dataset 1** (`calo1photons368`, `calo1pions533`): simulated ATLAS calorimeter showers, one row per shower with one energy (MeV) per detector voxel: 121,000 photon showers with 368 voxels and 120,800 pion showers with 533 voxels, from [Zenodo 8099322](https://doi.org/10.5281/zenodo.8099322), used with the challenge's own train and evaluation files. Features are `log1p` of the MeV value, then z-scored, k = 256, 1,024 and 4,096. Convert with `scripts/convert_physics_dataset.py` (`--eval-source`, `--energy-key`; the exact command is in each dataset YAML), then `keo run bench_calo1photons368` and `keo run bench_calo1pions533`. They are detector readouts, not embeddings, so they are reported separately (`docs/ASSUMPTIONS.md` A59, A62 to A65).
- **Quark-Gluon jets** (`qgjets150`, `qgfeat7`): 2,000,000 simulated jets (1,900,000 train, 50,000 validation, 50,000 test) from [Zenodo 3164691](https://doi.org/10.5281/zenodo.3164691) (Komiske, Metodiev and Thaler, CC BY 4.0), the files without charm and bottom jets. The same jets are turned into numbers in two ways: the 50 strongest particles with three values each (150 features), or 7 summary measurements of the whole jet. Both are z-scored, with k = 1,024, 4,096 and 16,384. Download the 20 files listed in `scripts/build_qg_jets.py`, build with `python scripts/build_qg_jets.py`, then `keo run bench_qgjets150` and `keo run bench_qgfeat7`. Jets are physics data, not embeddings, so they are reported separately (`docs/ASSUMPTIONS.md` A59, A66 to A71).
- **Top Quark Tagging jets** (`topjets150`, `topfeat7`, `topraw800`): 1,615,000 simulated jets, half from decaying top quarks and half from ordinary QCD jets (1,211,000 train; the published test file of 404,000 jets is split into 199,239 validation and 199,239 test jets after 5,522 duplicates are removed), from [Zenodo 2603256](https://doi.org/10.5281/zenodo.2603256) (Kasieczka, Plehn and others, CC BY 4.0). The published files contain exact duplicate jets, which is why the count drops. The same jets are turned into numbers in three ways: the 50 strongest particles centred on the jet with three values each (`topjets150`, 150 features, the main version), 7 summary measurements of the whole jet (`topfeat7`), or the published 200 x (E, PX, PY, PZ) columns as they are (`topraw800`, 800 features, a check at k = 4,096 only). All are z-scored; the first two use k = 1,024, 4,096 and 16,384. Fetch the two files with `python scripts/fetch_top_tagging.py` (Zenodo serves one connection very slowly, so it downloads in parallel chunks and checks the md5), install `pip install hdf5plugin` (the files are blosc compressed), build with `python scripts/build_top_jets.py`, then `keo run bench_topjets150`, `keo run bench_topfeat7` and `keo run ablate_topraw800`. Jets are physics data, not embeddings, so they are reported separately (`docs/ASSUMPTIONS.md` A59, A72 to A75).

## Installation

### Requirements

- Python 3.8 to 3.14 are supported (CI runs the tests on every one of them)
- Python 3.12 is recommended for the development environment
- Python 3.8 installs older library versions (for example numpy 1.24, scikit-learn 1.3, pandas 2.0), so numerical results may differ slightly in the last digits from newer Pythons. The provenance record stored with each run lists the library versions used.
- The adapter for the official faiss E-means (`faiss.contrib.e_means`) needs faiss-cpu 1.16 or newer, which itself requires Python 3.10 or newer. On Python 3.8 and 3.9 that adapter reports itself as unavailable; the reference implementations and the faiss Lloyd adapter work as usual.

Install KEO using pip:

```bash
pip install keo
```

### Development installation

Clone the repository and install dependencies using [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/rajveer43/keo.git
cd keo

uv sync
```

## Quick start

Run your first experiment:

```bash
# Download the GloVe-100 dataset (~460 MB)
keo download glove100

# The other datasets: nytimes256, fashionmnist784, gist960 (GIST alone is 3.8 GB)
keo list-datasets

# Run an end-to-end smoke test
keo smoke

# Generate figures from the smoke experiment
keo figures smoke

# Check available official implementations
keo adapters
```

The smoke experiment runs on a small subset of the dataset and takes approximately 10 seconds.

### Running experiments

Preview an experiment before execution:

```bash
keo run <name-or-path.yaml> --dry-run
```

Execute the experiment:

```bash
keo run <name-or-path.yaml>
```

Inspect experiment progress:

```bash
keo status <name>
```

Generate figures:

```bash
keo figures <name> --theme both
```

From a source checkout, prefix commands with `uv run`. For example:

```bash
uv run keo smoke
uv run pytest
```

### Data and results

KEO uses configurable directories for datasets, results, and experiment configurations.

| Environment variable | Purpose |
|---|---|
| `KEO_DATA_DIR` | Dataset storage |
| `KEO_RESULTS_DIR` | Experiment results |
| `KEO_CONFIGS_DIR` | Experiment configurations |

By default:

- Source installations use `data/` and `results/` within the repository.
- Installed packages cache datasets in `~/.cache/keo/data`.
- Results are written to `./results` relative to the current working directory.

## Methodology

### Implementation strategy

Each algorithm is evaluated through two separate implementations.

**1. Reference implementation**

Our own PyTorch CPU implementations, developed from the corresponding research papers.

**2. Official implementation**

The authors' released implementations, accessed through isolated worker processes and adapters, including Faiss `contrib/e_means`.

These implementations are never mixed within an experiment. Every result records its implementation provenance.

Clustering quality is compared across implementations. Wall-clock execution time is compared only within the same implementation to avoid misleading performance comparisons.

### Evaluation metrics

KEO tracks the following metrics:

| Metric | Description |
|---|---|
| MSE | Mean squared L2 distance to the assigned centroid, evaluated on training and held-out points. |
| Relative MSE (Gap) | Error relative to k-means run for 25 iterations from the same initialization and random seed. |
| Cluster health | Dead clusters, empty clusters, and Faiss imbalance factor. |
| Computational cost | Distance computations for assignment and index maintenance. |
| Wall-clock time | Fitting time, compared within the same implementation. |

MSE is computed using exact assignment in float64 precision on both training and held-out points.

Computational cost is reported in two forms:

- Actual distance computations performed.
- Nominal cell arithmetic.

This provides a hardware-independent perspective on algorithmic complexity.

### e-means configurations

KEO supports two e-means recipes:

- `official`: Uses the constants provided by the official implementation. This is the default configuration.
- `paper`: Uses the values specified in the research paper.

The two configurations differ slightly. All headline evaluations use the official recipe.

### Reproducibility and experiment tracking

Reproducibility is a central design principle of KEO.

Each experiment result is associated with a content hash derived from its configuration.

This provides several benefits:

- Experiments can resume after interruption.
- Previously completed result cells are not recomputed.
- Configuration provenance is preserved.
- Results remain traceable to their corresponding experimental settings.

### Figures and reporting

KEO generates six figures directly from stored experiment results.

Each figure includes:

- A corresponding CSV containing the exact plotted values.
- Light and dark theme variants.
- Data-driven headline calculations.

No headline metrics are manually entered into the figures.

## Project status

KEO is under active development. The experimental infrastructure and core algorithm implementations are complete, while the main benchmark and analysis phases remain in progress.

| Phase | Scope | Status |
|---|---|---|
| 0–2 | Specification, dataset pipeline, metrics, k-means | Complete |
| 3–4 | e-means and o-means reference implementations | Complete |
| 5 | Official implementation adapters | Complete |
| 6 | Result storage, resumable execution, figure generation | Complete |
| 7 | Full benchmark grid | In progress: GloVe-100 at full size (k = 4,096 / 16,384 / 32,768, 3 seeds, 252 cells) and NYTimes-256, Fashion-MNIST and GIST-960 at full size (3 seeds, 336 cells) are complete; GloVe-100 subsets (n = 100k to 1M) and seeds 3–9 not run |
| 8 | Analysis and report generation | Not started |
| 9 | Ablations, scaling-law transfer, secondary experiments | Not started |
| 10 | Hardening and packaging | Not started |

### Current validation

- 179 automated tests passing on the development machine.
- Smoke experiment covering 26 experimental cells.
- Successful end-to-end execution of the smoke pipeline.
- GitHub Actions CI badge tracks the latest Linux test run.

### Implementation agreement

On GloVe subsets, the reference e-means implementation matches the official implementation within approximately 0.2% on held-out error.

In the full runs, the two agree within 0.26% on GloVe-100 and within 0.70% on the other datasets at integer pass budgets. At fractional budgets (1.5 and 12.8 passes) they differ by up to 1.95%, so the 0.5% parity target is not met there on GloVe-100, NYTimes-256 (k = 16,384) or Fashion-MNIST. The suspected cause is a difference in the fractional-pass schedule, plus the remainder rows the reference drops from every epoch, but this has not been isolated by an experiment.

### Preliminary results

Median over 3 seeds, GloVe-100, NYTimes-256, Fashion-MNIST and GIST-960, Apple M4 CPU:

- e-means reaches the quality of 25 Lloyd iterations in about 1.4 to 3.2 passes over the data. The number needed depends on the dataset (NYTimes-256 at k = 16,384 needed about 3.1 to 3.2).
- o-means (our reconstruction) needs far fewer distance computations on GloVe-100 at larger k (0.26 full scans at k = 16,384 and 0.14 at k = 32,768, against 1.90 and 1.77 for e-means), a moderate amount on Fashion-MNIST and GIST-960, and little on NYTimes-256 (2.24 against 3.04 scans at k = 16,384). The reason for the NYTimes-256 result is not yet known.

**HIGGS (physics features, k = 4,096, reported separately):** e-means matches Lloyd@25 in a median of 1.73 passes (1.30 to 3.10 across seeds), o-means in 1.80 passes at 0.96 full scans against 1.69 for e-means. The curves are very flat (all within about ±0.5% of Lloyd@25), so the crossing points are noisy. Our e-means and the authors' agree within 0.30% at every budget there.

**CaloChallenge 2022 Dataset 1 (detector voxel energies, k = 256 / 1,024 / 4,096, reported separately):** on photons (121,000 showers, 368 voxels) and pions (120,800 showers, 533 voxels), e-means matches Lloyd@25 in about 1.1 to 1.9 passes, and o-means does it with 0.37 to 1.0 full scans against 1.2 to 1.8 for e-means, with the saving growing with k. Our e-means and the authors' agree within 0.5% except at 1.5 and 12.8 passes at k = 4,096 (up to 1.47%). Matching Lloyd's error did not mean finding Lloyd's clusters, and the cost to match changed from about 1 to about 5 passes depending on how the voxel energies were scaled. Details are in the [CaloChallenge post](https://rajveer43.github.io/keo/posts/calochallenge-calorimeter-showers/).

**Quark-Gluon jets (jet data, k = 1,024 / 4,096 / 16,384, reported separately):** on 1,900,000 training jets, in both the 150-feature and the 7-number version, e-means matches Lloyd@25 in a median of about 1.3 to 3.0 passes, and o-means does it with 0.22 to 1.67 full scans against 1.3 to 2.9 for e-means. Our e-means and the authors' agree within 0.5% at every budget on both. The cost depends on how a jet is turned into numbers (about 1.0 to 2.9 passes across five choices at k = 4,096), and the trend with k goes in opposite directions in the two main versions, for reasons we do not know. Matching Lloyd's error did not mean finding Lloyd's clusters. The clusters mostly sort jets by how many particles they contain and say little more than that count about quark versus gluon. Details are in the [Quark-Gluon post](https://rajveer43.github.io/keo/posts/quark-gluon-jets/).

**Top Quark Tagging jets (jet data, k = 1,024 / 4,096 / 16,384, reported separately):** on 1,211,000 training jets, e-means matches Lloyd@25 in a median of about 1.0 to 2.6 passes, and o-means does it with 0.19 to 1.17 full scans against 1.0 to 2.6 for e-means, again with the saving growing with k. Our e-means and the authors' agree within 0.28% at every budget on both versions. On the 150-feature version at k = 16,384 every seed was already at or below Lloyd@25 after one pass (at k = 4,096 this holds for o-means), so those costs are upper bounds; on the 7-number version the cost rises from about 1.5 to about 2.6 passes as k grows. At every k, e-means and o-means end 0.3% to 1.2% below Lloyd@25 after 12.8 passes, and we do not know why. The way a jet is turned into numbers matters a lot. On the published columns as they are (800 features, k = 4,096 only), neither method reached Lloyd@25 within 12.8 passes and both stayed 6% to 11% above it; but Lloyd itself was still 8% to 13% above its own 25-iteration error after 10 iterations there, so that comparison is against a method that had not settled. That version also has 160 features that are always zero, and one feature filled in only 3 training jets that reaches a z-score of 1,632. Cluster agreement and what the clusters mean were not analysed for these jets. The results are in `results/bench_topjets150`, `results/bench_topfeat7` and `results/ablate_topraw800`.

The full table and discussion are in the [first blog post](https://rajveer43.github.io/keo/posts/glove-e-means-o-means/) (section 11, HIGGS in 11.4) and in `results/cross_dataset/tables/match_lloyd25.csv`. A [video of how the clusters form on HIGGS](https://rajveer43.github.io/keo/#higgs) is on the website.

**Important: these are preliminary results, not benchmark conclusions.** There are three seeds per configuration, no significance tests, one machine, and the o-means numbers are for our reconstruction. Dataset size, dimension and k differ between datasets, so a difference between datasets cannot be put down to the data alone.

Results in `results/smoke/` are based on two repetitions at `k = 512`. They validate the experimental pipeline and should not be interpreted as answers to the research question.

## Limitations

The current evaluation has several limitations that should be considered when interpreting its results.

**1. o-means reconstruction**

The o-means paper has not been released. Its implementation is reconstructed using the available project page, with unspecified details documented as explicit assumptions. Conclusions about o-means therefore apply to this reconstruction.

**2. Hardware limitations**

The reference development environment uses an Apple M4 CPU without GPU execution for the reference implementations. GPU performance claims from the original papers cannot currently be reproduced in this environment.

Clustering quality and computational operation counts can still be evaluated.

**3. CPU timing limitations**

Index maintenance in o-means may have different performance characteristics on GPUs and CPUs. Consequently, CPU wall-clock measurements should not be treated as a definitive assessment of the algorithm's performance.

**4. Dataset coverage**

The current evaluation uses four ANN-Benchmarks datasets (GloVe-100, NYTimes-256, Fashion-MNIST, GIST-960), all image or text-derived vectors, plus five physics datasets: HIGGS at one k, CaloChallenge 2022 Dataset 1 (photons and pions) at three k, from one detector simulation, the Quark-Gluon jets at three k, from one event generator, and the Top Quark Tagging jets at three k, from one simulation setup. Results may not generalize to other kinds of data, such as sentence or multimodal embeddings, other particle-physics data or the larger CaloChallenge Datasets 2 and 3. Evaluating further datasets is tracked in the [issue tracker](https://github.com/rajveer43/keo/issues/14).

**5. Dataset novelty**

The claim that these datasets are independent is bounded to the dataset lists examined in the two papers. It is not a claim that they have never been used in previous clustering research. GIST-960 is a different dataset from the SIFT descriptors used in the e-means paper, but both are image descriptors.

## Repository structure

```text
keo/
├── configs/              # Dataset and experiment configurations
├── src/
│   └── keo/
│       ├── algos/        # k-means, e-means, o-means
│       │   └── adapters/ # Official implementation adapters
│       ├── bench/        # Experiment runner and result storage
│       ├── metrics/      # Evaluation metrics and operation counting
│       ├── analysis/     # Figure generation and analysis
│       └── data/         # Download, verification, preparation
├── scripts/              # Benchmark runners and the cross-dataset table
├── tests/                # Unit and phase-gate tests
├── results/              # Experiment outputs
├── blog/                 # Hugo site (landing page and blog post)
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
├── CHANGELOG.md
└── LICENSE
```

## References

### Clustering algorithms

- **e-means:** Bessa et al. (2026). *e-means: Outperforming k-means (in one-tenth the epochs).* [Paper](https://arxiv.org/abs/2611.09501) · [Project page](https://e-means.github.io)
- **o-means:** Bajaj, Nupur, Garg (2026). *o-means: Index the centroids, don't scan them.* Project page, November 2026. Paper not yet released.
- **Flash-KMeans:** GPU k-means baseline. [arXiv:2603.09229](https://arxiv.org/abs/2603.09229)
- **Faiss:** Douze et al. (2024). [arXiv:2401.08281](https://arxiv.org/abs/2401.08281)

### Related research

- **VQ-VAE:** van den Oord et al. (2017). [arXiv:1711.00937](https://arxiv.org/abs/1711.00937)
- **ANN-Benchmarks:** Aumüller et al. (2018). [arXiv:1807.05614](https://arxiv.org/abs/1807.05614)
- **GloVe:** Pennington et al. [Project page](https://nlp.stanford.edu/projects/glove/)
- **VIBE:** [arXiv:2505.17810](https://arxiv.org/abs/2505.17810)

### Classical foundations

- Lloyd (1982). *Least squares quantization in PCM.*
- Arthur and Vassilvitskii (2007). *k-means++: The advantages of careful seeding.*
- Sculley (2010). *Web-scale k-means clustering.*

## Contributing

Contributions are welcome, and you do not need to write code to help. Running the benchmark on a GPU, suggesting a dataset, or reviewing the o-means reconstruction are all useful. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to set up, what a good pull request looks like, and the rules that keep the benchmark trustworthy. Please follow the [Code of Conduct](CODE_OF_CONDUCT.md). To report a security problem, see [SECURITY.md](SECURITY.md).

If you use KEO in your work, please cite it using [CITATION.cff](CITATION.cff) or the DOI badge above.

## License

KEO is released under the [MIT License](https://github.com/rajveer43/keo/blob/main/LICENSE).

The datasets are not redistributed with the package. They are downloaded from ANN-Benchmarks and remain subject to their respective terms.

---

<p align="center">
  <b>KEO — Reproducible clustering research.</b>
  <br>
  Built for transparent, controlled, and reproducible evaluation.
</p>
