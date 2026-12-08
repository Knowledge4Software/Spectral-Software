#!/usr/bin/env bash
# Run from the pinned checkout on the assigned GPU node with its venv active.
set -euo pipefail

data_root=$(realpath "$1")
output=$(realpath -m "$2")
funded_until=$3
prior=$(realpath "$4")
shift 4
mkdir -p "$output"
eval_until=$((funded_until - 600))
train_until=$((funded_until - 1500))
python -m scripts.run_atcoder_b300 verify --data "$data_root" --output "$output"
python -m scripts.evaluate_atcoder_b300 --audit-only \
  --data "$data_root/atcoder_revision_common_support_v2" \
  --training "$output" --output "$output/_paper" --prior-spectral "$prior"

python - <<'PY'
import torch
assert torch.cuda.device_count() == 8
for i in range(8):
    device = torch.device("cuda", i)
    a = torch.ones((256, 256), device=device)
    assert (a @ a)[0, 0].item() == 256
    torch.cuda.synchronize(device)
    print(i, torch.cuda.get_device_name(device), "CUDA kernel OK", flush=True)
PY

data="$data_root/atcoder_revision_common_support_v2"
if [[ ! -f "$data/metadata.json" ]]; then
    data="$data/clean_data"
fi
if [[ "$*" == *--fast-inputs* ]]; then
    CUDA_VISIBLE_DEVICES=0 python -m scripts.smoke_atcoder_b300 --data "$data"
fi

train_status=0
python -m scripts.run_atcoder_b300 train \
  --data "$data_root" --output "$output" --funded-until "$train_until" "$@" \
  || train_status=$?
printf 'training exit: %s\n' "$train_status"

remaining=$((eval_until - $(date -u +%s)))
if (( remaining > 0 )); then
    CUDA_VISIBLE_DEVICES=0 timeout --kill-after=10s "$remaining" \
      python -m scripts.evaluate_atcoder_b300 \
        --data "$data" --training "$output" --output "$output/_paper" \
        --prior-spectral "$prior" --until "$eval_until"
fi
