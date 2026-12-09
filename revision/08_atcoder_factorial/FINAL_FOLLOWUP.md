# Final AtCoder follow-up

The earlier accuracy-selected run (phase 01, `atcoder_full_seed42_input_v2_complete.zip`) and later F1 confirmation (phase 06, `atcoder_full_seed42_f1_confirmation_v1_complete.zip`) used the same audited data hash, spectral model, seed 42, seven auxiliary weights, AMP and T4 GPU type. Both used a 100-epoch cap, 10 minimum epochs and patience of 10. Embedded training and numerical code differ, including the later validation FP32 retry. See the saved checkpoints, status records and embedded sources in the two archives, and the manuscript RQ3 and split-audit manifests.

| Rule used during training | Selected epoch | F1 | Accuracy | AUROC | Threshold | Observed epochs |
|---|---:|---:|---:|---:|---:|---:|
| Accuracy | 50 | .793623 | .783400 | .856142 | .293100864 | 60 |
| F1 | 11 | .668282 | .507067 | .506531 | .505622625 | 21 |

Both stopped by patience. Observed AUROC spans 0.48458–0.86331 and 0.49218–0.51468, respectively. Neither archive has per-epoch validation probability exports or complete per-epoch weights. The histories show both metrics at the original threshold, which is insufficient for exact counterfactual selection. The largest observed AUROC in the second trajectory is 0.51468, independent of threshold.

The script uses the original threshold search over validation scores and the all-negative operating point. Threshold ties use the secondary metric and then the higher threshold after metric rounding to 12 places. Epoch ties use the secondary metric and then the earliest epoch. The 10-epoch minimum gates stopping. It does not gate checkpoint eligibility. The new primary run keeps the F1 stopping rule. Raw scores and the winning weights under each rule allow replay with each rule's patience over the observed prefix. A rule still active at the end of that prefix has an observed-prefix winner only. A difference in selected AUROC would demonstrate selection sensitivity within that trajectory. AUROC variation across epochs shows changes in ranking. This design cannot identify the cause of the historical discrepancy or recover unobserved epochs.

The full hard-negative coefficient is 0.20. The zero and half-weight cells set it to 0 and 0.10. All six other auxiliary terms remain enabled. The grid uses validation F1 for selection and the same three seeds (42, 123, 231). Reuse spectral 0, spectral 0.20 and mean/max 0.20 only with the verified complete weights. Nine grid jobs are fresh when all nine references survive: spectral 0.10, mean/max 0 and mean/max 0.10. The instrumented seed-42 replay is a separate fresh job. Replay seeds 123 and 231 are optional backfill after grid work. The queue stays within the requested AtCoder experiment family.

Each archived progress checkpoint is about 48 MB. A replay uses up to 6 MB for 100 float32 validation exports and about 24 MB for two model snapshots, in addition to its progress checkpoint. Allow at least 3 GB each on scratch and persistent storage for the batch, temporary checkpoint writes and score exports, in addition to code, data and environment. Historical T4 training plus validation took 3.96 and 1.28 hours. The B300 runtime for this batch is unknown.

## Spare-GPU work

After the weight grid, missing references, and original-protocol replay
repeats, the lease launcher automatically admits seven additional jobs
on free GPUs, subject to the same training cutoff. The first three
are spectral/full selection replays with a fixed 40-epoch budget
(seeds 42, 123, 231). Patience is set to 40 for these runs so training
can continue through the shared budget. Offline selection applies the
original 10-epoch patience to both rules and separately reports the
unrestricted best epoch within the observed trajectory. The fixed-budget
runs use the same audited data and loss weights as the reproduction.

The last four are single-seed validation probes at hard-negative
weights 0.05 and 0.15 for spectral and mean/max, all using seed 42.
They provide an exploratory view between the primary grid values.
All seven additional jobs are validation-only and stay outside the
held-out factorial and paired primary comparisons. Preserve partially
completed artifacts. The launcher retains the 25-minute evaluation
and export reserve. With all nine archived references available, the
queue holds 19 jobs including the seven additional jobs. If only the
three staged spectral/full references are available, it holds 25.

## Marshall

Use the `atcoder-final-followup` GitHub branch of Knowledge4Software/Spectral-Software. Pin its resolved commit in a fresh run directory. Reuse the audited AtCoder data and prior verified same-workspace output at `/data/workspace/spectra-b300/runs/20261208T152113Z-12be8b6/output` if accessible. The Spain relay already has the audited dataset. It also has the three spectral full reference ZIPs under `final-followup/phase06/` in its existing restricted root. Use the existing handoff's RSA fingerprint and restricted read-only rsync. Verify the archive's published dataset hash and the phase-06 SHA256SUMS. A new workspace needs its own authorized read key. No other dataset is required.

Before any booking, resolve the data root, previous output, phase-06 archive and new restore directories. Install dependencies in a CPU-capable environment for preflight. Run the following in the new checkout. Omit an optional source flag if its artifacts are unavailable. Validate previous B300 files against the verified copy manifest and confirm their recorded standard input mode.

```bash
python -m scripts.stage_atcoder_followup_references --previous "$PRIOR_OUTPUT" --phase06 "$PHASE06" --output "$RESTORE"
python -m scripts.atcoder_final_followup verify --data "$DATA_ROOT" --output "$NEW_OUTPUT" --references "$RESTORE/references.json"
```

Once explicitly authorized by the user, request one 8-GPU B300 with a maximum of three paid hours and $96 at the previously quoted $32/hour. Verify the live price, budget and unattended launch and release support. Calculate the funded cutoff from the actual assignment time, live balance and lease expiry. Prepare the detached controller and copy-back before booking. On assignment create staging directories, then overlap environment setup from the staged source with dataset and reference transfers. Stage a node-side references.json and matching reference-sha256.json with paths rewritten to the node's verified files. Use the active CUDA environment.

```bash
bash scripts/launch_atcoder_final_followup.sh "$DATA_ROOT" "$NODE_OUTPUT" "$FUNDED_UNTIL_UTC_EPOCH" --references "$NODE_RESTORE/references.json" --include-missing-references
```

The first worker starts spectral/full seed 42 with validation capture. Spare GPUs run spectral 0.10 (seed 42 first), then the mean/max zero and half cells. Missing reference cells follow the new grid cells, then the optional replay seeds. The launcher checks CUDA on all eight devices and reserves the final 25 minutes for evaluation and export. Stop admitting work ten minutes before the training cutoff. Copy outputs to persistent storage every ten minutes and before release. If authorized, start the existing validation publisher with the results deploy key and a new gpu-results branch after a dry-run push. Keep private checkpoints and predictions in persistent storage. Verify final hashes and report completed, partial, failed and unstarted jobs before the authorized release.

For the priority replay alone, use the same environment and a fresh output directory:

```bash
python -m scripts.atcoder_final_followup train --single-run --gpus 0 --data "$DATA_ROOT" --output "$NEW_OUTPUT" --until "$TRAIN_UNTIL_UTC_EPOCH"
```

Training writes `progress.pt`, `status.json`, logs and `selection-replay.json` for replay jobs with observed epochs. Frozen evaluation writes `_followup/frozen-*.json`, per-seed F1 and AUROC under `_followup/scores/`, and paired F1 contrasts for completed three-seed comparisons in `_followup/summary.json`. If evaluation needs more time, rerun it on CPU from the verified output:

```bash
CUDA_VISIBLE_DEVICES="" python -m scripts.atcoder_final_followup evaluate --data "$DATA_ROOT" --output "$NEW_OUTPUT" --references "$RESTORE/references.json" --freeze-test
```

After an interruption, a validation-only replay can be regenerated from
the persisted observed epochs. It needs no GPU or dataset extraction.

```bash
python -m scripts.atcoder_final_followup replay --output "$NEW_OUTPUT" --job atcoder_selection_replay_spectral_full_seed42
```
