#!/bin/zsh
# Runs the independent-dataset benchmarks one after another (resumable: finished cells are skipped).
# Usage: scripts/run_benchmarks.sh [name ...]   default: fashionmnist784 nytimes256 gist960
# Needs the datasets downloaded first (keo download <name>). Logs: results/bench_<name>/logs/run.log
cd "$(dirname "$0")/.."
names=("$@"); [[ ${#names[@]} -eq 0 ]] && names=(fashionmnist784 nytimes256 gist960)
for n in $names; do
  mkdir -p results/bench_$n/logs
  echo "=== $n start $(date -u +%FT%TZ)" | tee -a results/bench_$n/logs/run.log
  caffeinate -dims .venv/bin/keo run bench_$n 2>&1 | tee -a results/bench_$n/logs/run.log
  echo "=== $n end $(date -u +%FT%TZ)" | tee -a results/bench_$n/logs/run.log
done
