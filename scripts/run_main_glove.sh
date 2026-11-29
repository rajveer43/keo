#!/bin/zsh
# Runs main_glove tiers A and B back to back. Usage: scripts/run_main_glove.sh | tee results/main_glove/logs/run_AB.log
cd "$(dirname "$0")/.."
for t in A B; do
  echo "=== tier $t start $(date -u +%FT%TZ)"
  .venv/bin/keo run main_glove_tier$t
  echo "=== tier $t end $(date -u +%FT%TZ) exit=$?"
done
