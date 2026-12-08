"""Run only the predeclared AtCoder readout and hard-negative follow-ups."""
import argparse
from pathlib import Path
import time

from scripts import run_revision_server as server

SEEDS = (42, 123, 231)
MEAN_MAX = tuple(f"atcoder_mean_max_seed{s}_full_objective_v1" for s in SEEDS)
BCE = tuple(f"atcoder_mean_max_classification_only_seed{s}_readout_check_v1" for s in SEEDS)
HARD_NEGATIVE = tuple(f"atcoder_without_hard_negative_seed{s}_f1_v1" for s in (231, 42, 123))
JOBS = MEAN_MAX + BCE + HARD_NEGATIVE


def checkpoint_complete(output, job):
    paths = list((output / job).rglob("progress.pt"))
    return len(paths) == 1 and server.usable_json(paths[0].with_name("status.json")).get("complete") is True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "train"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--funded-until", type=float, help="Conservative absolute UTC Unix timestamp")
    parser.add_argument("--fast-inputs", action="store_true", help="Enable only after real-data parity check")
    args = parser.parse_args()
    args.data, args.output = args.data.resolve(), args.output.resolve()
    catalog = server.make_catalog()
    roster = [catalog[job] for job in JOBS]
    bundle = server.find_bundle(args.data, "atcoder")
    for job in roster:
        server.compile_cells(job, args.output / job["id"], args.output)
    if args.command == "verify":
        print(bundle)
        print("Verified", len(roster), "explicit jobs")
        for job in JOBS:
            print(job, "saved completion" if checkpoint_complete(args.output, job) else "training candidate")
        return 0
    if args.funded_until is None:
        parser.error("--funded-until is required for training")
    remaining = args.funded_until - time.time()
    if remaining < 600:
        parser.error("Less than ten minutes remain before the training cutoff")
    args.lease_hours = None
    args.absolute_training_deadline = time.monotonic() + remaining
    args.minimum_admission_seconds = 600
    args.checkpoint_grace_seconds = 120
    roster = [job for job in roster if not checkpoint_complete(args.output, job["id"])]
    if not roster:
        return 0
    args.profile = "remaining"
    args.inputs = args.output
    args.config = args.session_hours = None
    args.final = args.resume_first = False
    args.idle_minutes = 25
    args.gpu_telemetry = True
    args.threads = 4
    return server.run_queue(roster, args, catalog)


if __name__ == "__main__":
    raise SystemExit(main())
