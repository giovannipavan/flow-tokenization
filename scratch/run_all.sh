#!/bin/bash
# Final runs on the regenerated data: B0-B4 at 3M, B2-B4 at 1M and 10M, B5 at 3M (seeds 0-2)
set -x
uv run python -m flowtok.run_baselines configs/default.yaml --models b0 b1
for s in 0 1 2; do
  uv run python -m flowtok.run_baselines configs/default.yaml --models b2 b3 b4 --seed $s
done
for cfg in lc_1m lc_10m; do
  for s in 0 1 2; do
    uv run python -m flowtok.run_baselines configs/$cfg.yaml --models b2 b3 b4 --seed $s
  done
done
for s in 0 1 2; do
  uv run python -m flowtok.run_baselines configs/b5.yaml --seed $s
done
uv run python -m flowtok.summarize
