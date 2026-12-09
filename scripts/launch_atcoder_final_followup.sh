#!/usr/bin/env bash
# Execute from the checkout with the server environment active.
set -euo pipefail

data_root=$(realpath "$1")
output=$(realpath -m "$2")
funded_until=$3
shift 3
mkdir -p "$output"
train_until=$((funded_until - 1500))
eval_until=$((funded_until - 600))

python - <<'PY'
import torch
assert torch.cuda.device_count() == 8
for i in range(8):
    device = torch.device("cuda", i)
    x = torch.ones((256, 256), device=device)
    assert (x @ x)[0, 0].item() == 256
    torch.cuda.synchronize(device)
    print(i, "CUDA kernel OK", flush=True)
PY

python -m scripts.atcoder_final_followup train --data "$data_root" \
    --output "$output" --until "$train_until" --replay-repeats --backfill "$@"

remaining=$((eval_until - $(date -u +%s)))
if (( remaining > 0 )); then
    CUDA_VISIBLE_DEVICES=0 timeout --kill-after=10s "$remaining" \
        python -m scripts.atcoder_final_followup evaluate --data "$data_root" \
        --output "$output" --until "$eval_until" --freeze-test "$@"
fi
