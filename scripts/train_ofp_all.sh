#!/usr/bin/env bash
# Sequential by design: assign a GPU with CUDA_VISIBLE_DEVICES before launching.
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
read -r -a seeds <<< "${OFP_SEEDS:-0}"
for task in adroit_hammer adroit_door adroit_pen dexart_laptop dexart_faucet dexart_bucket dexart_toilet; do
    for seed in "${seeds[@]}"; do
        bash "$repo_dir/scripts/train_ofp.sh" "task=$task" "seed=$seed" "$@"
    done
done
