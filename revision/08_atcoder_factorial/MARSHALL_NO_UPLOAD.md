# Add this handoff block when using a new Marshall workspace

No local uploads are needed. Fetch the launcher and instructions from the
atcoder-b300-handoff branch of Knowledge4Software/Spectral-Software. The
audited dataset and the kit with the six frozen spectral exports are staged
privately on the Spain relay at /srv/spectra-atcoder-b300. Use that relay
in place of any attachment mentioned below.

Before requesting a node, generate the pull key in the new workspace if
it does not exist:

    install -d -m 700 ~/.ssh
    test -f ~/.ssh/spectra_atcoder_pull || ssh-keygen -q -t ed25519 -N '' -f ~/.ssh/spectra_atcoder_pull -C spectra-atcoder-b300
    cat ~/.ssh/spectra_atcoder_pull.pub

Return only the public key for read-only access. After it is registered,
fetch the inputs in the workspace terminal:

    set -euo pipefail
    umask 077
    root=/data/workspace/spectra-b300
    mkdir -p "$root/downloads" "$root/kit" "$root/data/atcoder_revision_common_support_v2"
    ssh-keyscan -T 10 -t rsa 85.155.226.144 > ~/.ssh/known_hosts.spectra_atcoder
    test "$(ssh-keygen -lf ~/.ssh/known_hosts.spectra_atcoder | awk '{print $2}')" = 'SHA256:pwczETuMj2mzJ+u8MVJvFCa7V1Ie+QgyefzoSrzJUZM'
    relay_ssh="ssh -i $HOME/.ssh/spectra_atcoder_pull -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$HOME/.ssh/known_hosts.spectra_atcoder"
    for artifact in SPECTRA-AtCoder-B300.zip atcoder_revision_common_support_v2.zip; do
      rsync -rt --partial -e "$relay_ssh" "root@85.155.226.144:./$artifact" "$root/downloads/"
    done
    cd "$root/downloads"
    printf '%s  %s\n' 672ffa6f012f4f0078944be64c0b68e49836fefac0873edc8680ed5aa1b38ae3 SPECTRA-AtCoder-B300.zip 3525d3a750d395fd912da6879f96986dc4d9fa639fd78293c4c542c7d62d7318 atcoder_revision_common_support_v2.zip | sha256sum -c -
    unzip -oq SPECTRA-AtCoder-B300.zip -d "$root/kit"
    (cd "$root/kit" && sha256sum -c SHA256SUMS)
    unzip -oq atcoder_revision_common_support_v2.zip -d "$root/data/atcoder_revision_common_support_v2"

If the original Kaggle weights are unavailable after checking authorized
storage, train the missing BCE and full-loss AtCoder mean/max cells from
scratch. Put all six in the first wave and fill the remaining slots with
the hard-negative jobs (231 first). Continue compatible partial states if
available. If joining the queue after the admission cutoff, report the
unstarted IDs as pending. Do not retry failed jobs blindly. The three
completed spectral seeds for each objective are already included as frozen
test prediction exports, so no spectral retraining is needed.

After staging, continue with the full prompt below. Proceed on assignment
using a detached shell controller that works while I am offline. Before
booking, verify both the launch and release triggers are supported here.

# Marshall prompt for a fresh workspace

Prepare and run the SPECTRA AtCoder revision batch. This workspace has no
prior history. I authorize one eight-GPU B300 lease for up to three paid hours
and up to $96 at a quoted node rate of $32/hour. Before booking, verify the live
rate, balance, and release procedure. Proceed automatically after preflight
passes. If the quoted rate is higher or automatic release cannot be arranged,
report the blocker before booking. On assignment, use the earlier of the live
balance exhaustion, lease expiry, and assignment plus three hours as the
deadline. I authorize release after successful final persistent copy or at
the budget deadline, whichever comes first.

## Stage before booking

1. Clone https://github.com/Knowledge4Software/Spectral-Software.git using
   the atcoder-b300-handoff branch in persistent storage. Record its commit.
   Use that checkout for code and the kit's prior-spectral directory for the
   six frozen spectral exports. Use that directory as PRIOR_SPECTRAL.
2. Use the audited AtCoder bundle fetched from the relay in the steps above.
   The original repository-format archive SHA-256 is
   3525d3a750d395fd912da6879f96986dc4d9fa639fd78293c4c542c7d62d7318.
   Kaggle wrapper archives can have different hashes. Use
   load_pair_data(require_disjoint=False) to verify the unpacked inputs
   against data hash
   787cd8526f68728f416d5109bb3a809f6c30b964cb915dad31c889600b3e0247.
   Require 15,000 test pairs. The bundle directory may contain clean_data.
   No CodeNet, BigCloneBench, CodeBERT, or Qwen download is needed for this batch.
3. Recover compatible completed mean/max BCE weights from the original three
   phase-07 notebook outputs if accessible. Local paper records contain
   validation summaries for those jobs. A summary is insufficient to score
   the test. Look for prior hard-negative seed 231 in authorized storage
   (the previous snapshot used atcoder_without_hard_negative_seed231_f1_v1).
   Do the same for completed hard-negative seeds 42 and 123 and any of
   the full-objective mean/max arms. Place each recovered job under
   /data/workspace/spectra-b300/restore/<job-id>/<experiment-dir>/ with
   progress.pt and status.json together. Preserve server-job.json and
   the original input mode for partial training. Only import trusted
   checkpoints. Use audit-only below. Keep prior versions intact.
4. Generate new workspace SSH keys only if needed. For the Spain relay
   use a read-scoped key and verify the host identity through a trusted
   source before copying. The existing relay, if available, is
   85.155.226.144 and the previously recorded RSA fingerprint is
   SHA256:pwczETuMj2mzJ+u8MVJvFCa7V1Ie+QgyefzoSrzJUZM. Use an authorized
   scoped directory or ask for an artifact upload. Avoid copying /root or
   the old allocation wholesale. Leave at least 10 GiB free on the relay.
   For GitHub publishing use a new write-enabled deploy key on
   koushamoeini/spectral-results and verify with a dry run. Keep the
   private key in this workspace. GitHub publishing is optional.
5. Preflight with the actual dataset and payload paths. Execute these from
   the pinned checkout, in an environment with PyTorch and repo dependencies.

   python -m scripts.run_atcoder_b300 verify --data /data/workspace/spectra-b300/data --output /data/workspace/spectra-b300/restore
   python -m scripts.evaluate_atcoder_b300 --audit-only --data /data/workspace/spectra-b300/data/atcoder_revision_common_support_v2 --training /data/workspace/spectra-b300/restore --output /data/workspace/spectra-b300/preflight --prior-spectral /data/workspace/spectra-b300/prior-spectral

   To verify the unpacked inputs, set ATCODER_DATA to the directory that
   contains metadata.json and run:

   python -c 'import sys; from pathlib import Path; from spectral_code.revision.training import load_pair_data; from scripts.evaluate_atcoder_b300 import DATA_HASH; _, frames, digest = load_pair_data(Path(sys.argv[1]), require_disjoint=False); assert digest == DATA_HASH and len(frames["test"]) == 15000; print(digest)' "$ATCODER_DATA"

   Report verified completed
   weights, compatible resumes, and fresh jobs. If available, run the
   trajectory audit before booking with the earlier accuracy-selected
   AtCoder full seed-42 archive and the F1-selected full seed-42 archive.
   Its output belongs in persistent storage. The kit includes a locally
   generated report in diagnostics/atcoder-trajectory-audit.json.

## Assignment and launch

Make a fresh run ID. Stage the source, small AtCoder bundle, recovered job
directories and prior-spectral exports to node scratch. Use the existing
CUDA install if compatible, otherwise use bash scripts/setup_revision_server.sh.
Complete preflight and write the detached assignment script before booking.
On assignment, create staging directories immediately and overlap setup and
transfers. Prefer a node image with CUDA PyTorch ready. Dispatch the primary
AtCoder workers as soon as the CUDA checks pass. Optional diagnostics and
publisher setup can proceed independently. Record assignment, setup, and
first-worker timestamps.

Start an independent workspace-side rsync loop before training, every ten
minutes, excluding *.tmp. Retry transient copy failures. Use a detached
node process with logs and a detached workspace copy-back and final-release
controller. Never start multiple schedulers for the same tree.

From the checkout on the assigned node, with the server venv activated:

    bash scripts/launch_atcoder_b300.sh "$DATA_ROOT" "$NODE_OUTPUT" "$FUNDED_UNTIL_UTC_EPOCH" "$PRIOR_SPECTRAL"

DATA_ROOT is the parent of atcoder_revision_common_support_v2, NODE_OUTPUT
is the restored output root, PRIOR_SPECTRAL is the directory shipped in
the kit, and FUNDED_UNTIL_UTC_EPOCH is the absolute cutoff calculated from
live billing. The wrapper checks all eight GPU kernels and queues explicit
jobs in priority order. Default to standard input mode for fresh jobs.
Pass --fast-inputs only for verified compatible resumes or if desired for
the whole selected batch, after both real-data smoke paths pass. A mixed
mode checkpoint batch needs separate worker groups with disjoint GPU IDs
and separate output trees, or leave mismatched checkpoints untouched.
Never change an existing checkpoint's input mode. Reconcile results from
separate trees into one evaluation tree only after training stops.

First wave: full-objective mean/max seeds 42, 123, 231; missing BCE mean/max
seeds 42, 123, 231; no-hard-negative seeds 231, 42, 123 in that order.
Completed compatible weights skip training. If six or more fresh core jobs
already occupy GPUs, the hard-negative run takes the remaining slots in
that order. Use the completion flags and frozen thresholds. Keep the
100-epoch cap, 10-minimum-epoch and 10-patience rules, and validation F1
selection. Time-cutoff checkpoints are continuation artifacts.

If all six mean/max jobs finish early or their weights have all been
recovered, preserve that milestone and do the readout timing described
below before deciding whether to release. Use an otherwise idle GPU and
record both per-model result files.

The training watchdog reserves the last 25 minutes for evaluation and export.
Workers get two minutes for their graceful checkpoint stop before that
watchdog. New jobs need at least ten minutes before the training cutoff.
The evaluation stops ten minutes before the funded deadline to protect
the final copy.

The wrapper schedules registered AtCoder-only held-out inference after
training. This inference is authorized for the fixed roster of completed
checkpoints and uses six existing spectral exports. Keep held-out results
out of model selection. Keep the private summary, frozen roster, predictions
and paired bootstrap outputs under NODE_OUTPUT/_paper and copy them back.
If the deadline interrupts evaluation, finish later from the backed-up
weights without retraining. On an idle GPU, optional readout timing uses
benchmark_atcoder_b300 with completed spectral BCE and mean/max BCE seed-42
weights. This is model-only compute on common resident inputs. It does
not measure C4 or preprocessing. Keep diagnostics and unfinished jobs
visible in the manifest.

Use NODE_OUTPUT/_paper/paper-readiness.json when selecting new manuscript
results. Report the full 2 x 2 only if all three seeds in every cell and
the paired interaction are complete. Report the three-seed BCE readout
comparison independently if it and its paired analysis are complete.
Keep unfinished factorial and hard-negative results in the private run
manifest. Scope the paper's claims to completed evidence.

If GitHub verification passed, use scripts/publish_server_results.py
from the workspace with a unique gpu-results/<run-id> branch, remote
git@github.com:koushamoeini/spectral-results.git and the node's absolute
publisher script path. Publish validation summaries only. Copy the full
results to /data/workspace/spectra-b300/runs/<run-id>/output. At the end,
verify final persistent copies, record completed/incomplete/not started
jobs and test coverage, and release as authorized. Do not book a second
node or extend the allocation.
