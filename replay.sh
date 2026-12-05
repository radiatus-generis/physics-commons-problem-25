#!/usr/bin/env bash
set -euo pipefail
for N in 72 85 100 110 130 150 161 218 250 400; do
  python3 optimize_p25.py --n "$N" --seeds 16
  python3 optimize_p25.py --n "$N" --from-submission --polish-slp
done
for N in 85 110 130 161 218 250 400; do
  python3 optimize_p25.py --n "$N" --from-submission --rattle-trials 16
done
for N in 100 150; do
  python3 optimize_p25.py --n "$N" --from-submission --polish-slp
done
