# Changelog

All notable changes to KEO are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- HIGGS benchmark (`higgs28`): config, `bench_higgs28` experiment, results, figures and a row in the cross-dataset table. It is a tabular physics dataset and is reported separately from the embedding datasets.
- A video of how 4,096 clusters form on HIGGS, on the website. Every frame is drawn from a re-fit of seed 0 whose snapshots match the stored results exactly.
- The website shows HIGGS in its own section with the video, and the blog post has a new section 11.4.

### Fixed

- `keo.data.convert` stored the source and output paths in the HDF5 attributes, so the same conversion gave different bytes (and a different SHA-256) in different folders. The attributes are now path-independent, and a test checks that two builds are byte-identical. The array data was never affected.

## [0.1.5]

### Added

- Three more datasets from ANN-Benchmarks: `nytimes256`, `fashionmnist784` and `gist960`, with SHA-256 pinned configs and experiment configs `bench_nytimes256`, `bench_fashionmnist784` and `bench_gist960` (same protocol and budgets as the GloVe-100 run, 3 seeds). `keo download <name>` fetches them; GIST-960 alone is 3.8 GB.
- Dataset converter for tabular and particle-physics data: `keo.data.convert` and `scripts/convert_physics_dataset.py` read CSV, Parquet or plain HDF5 arrays and write the `train` / `test` HDF5 layout with a seeded split. Non-finite rows are dropped and counted, and list-valued columns (jet constituents) are padded or truncated to a fixed length.
- `standardize: true` dataset option: per-feature z-score fitted on the training rows only, reported by `keo data-info`. It cannot be combined with `normalize`.
- `source.type: local` for datasets produced by the converter. `keo download` verifies the file's size and SHA-256 instead of fetching it.
- `scripts/cross_dataset_table.py` builds the cross-dataset "cost to match Lloyd@25" table; `scripts/run_benchmarks.sh` runs the three new experiments.
- A project website (Hugo, GitHub Pages) with the blog post, and a light/dark theme toggle.
- Phase 7 experiment configs: `configs/experiments/main_glove.yaml` (full grid) and per-tier files `main_glove_tier{A,B,C,D}.yaml`.
- `results/main_glove/RUN_SUMMARY.md`: factual summary of the Tier A–B run (preliminary, 3 seeds, CPU).

### Changed

- The README, citation metadata and blog post describe results on four datasets instead of one. The results are preliminary (3 seeds, one machine, our own o-means reconstruction).
- No algorithm behaviour changed.

## [0.1.4]

### Added

- Contributor documentation: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `SUPPORT.md`, issue and pull request templates.
- Package metadata: PyPI keywords, classifiers and project URLs.

### Fixed

- `keo` CLI options declared with `X | None` crashed on Python 3.9 and earlier; they now use `Optional[...]`, and the CLI module no longer uses string annotations so Typer keeps its `Annotated` option metadata on 3.8/3.9.
- `test_parity_pairs_same_seed_and_budget` read its CSV with pandas' fast float parser, which is not round-trip exact and made the test fail by roundoff on one Python/pandas combination; it now reads with `float_precision="round_trip"` (tolerance unchanged).

### Changed

- Python support widened from 3.10+ to 3.8 through 3.14. The tests run on every one of these versions in CI.
- Dependency lower bounds are now split by Python version: Python 3.9+ keeps the previous bounds, and Python 3.8 uses older releases (numpy 1.24, scipy 1.10, scikit-learn 1.3, pandas 2.0, matplotlib 3.7, faiss-cpu 1.7.4). `typing_extensions` is required on Python 3.8 only.
- The official faiss E-means adapter needs faiss-cpu >= 1.16, which requires Python >= 3.10, so on Python 3.8 and 3.9 it reports itself as unavailable.
- No algorithm behaviour changed. On Python 3.8 results may differ slightly in the last digits because of the older library versions.

## [0.1.3]

- Package metadata and Zenodo archive fixes.

## [0.1.2]

- Added `CITATION.cff` and the DOI badge.

## [0.1.1]

- Added badges and the tests workflow.

## [0.1.0]

- First release: k-means, e-means and o-means reference implementations, official-code adapters, resumable runner, six figures, and the GloVe-100 pipeline.
