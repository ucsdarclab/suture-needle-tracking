#!/bin/bash
# Run the authors' run.sh arguments headless, with and without the update step, then score.
set -e
cd "$(dirname "$0")/.."
SEEDS="${SEEDS:-0}"
for s in $SEEDS; do
  python docker/headless.py --seed "$s"
  python docker/headless.py --seed "$s" --no-update
done
python docker/evaluate.py --seeds $SEEDS
