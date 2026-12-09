"""Run and evaluate the final AtCoder checkpoint-selection and loss-weight batch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import sys
import time

import numpy as np
import pandas as pd
import torch

from scripts import run_revision_server as server
from scripts.evaluate_atcoder_b300 import DATA_HASH, Deadline, write_json
from spectral_code.revision import training as train
from spectral_code.revision.data import pair_code_ids
from spectral_code.revision.model import RevisionModelConfig
from spectral_code.revision.progress import install_progress
from spectral_code.revision.protocol import RunConfig, choose_threshold, fingerprint
from spectral_code.revision.statistics import paired_comparison
from spectral_code.revision.versioning import training_implementation_hash

SEEDS = (42, 123, 231)
REPLAY = "atcoder_selection_replay_spectral_full_seed42"
REPLAY_REPEATS = tuple(f"atcoder_selection_replay_spectral_full_seed{s}" for s in (123, 231))
FIXED_REPLAYS = {f"atcoder_selection_fixed40_spectral_full_seed{s}": s for s in (42, 123, 231)}
RULES = ("F1", "Accuracy")
FULL = train.LOSS_WEIGHTS["hard_negative_weight"]
WEIGHT_PROBES = {
    f"atcoder_hard_negative_probe_{readout}_{label}_seed42": (readout, weight, 42)
    for readout in ("spectral", "mean_max")
    for label, weight in (("quarter", FULL / 4), ("three_quarters", round(FULL * 3 / 4, 8)))
}
REPLAY_JOBS = (REPLAY, *REPLAY_REPEATS, *FIXED_REPLAYS)
BACKFILL = (*FIXED_REPLAYS, *WEIGHT_PROBES)


def grid_id(readout, weight, seed):
    label = {0: "zero", FULL / 2: "half", FULL: "full"}[weight]
    return f"atcoder_hard_negative_{readout}_{label}_seed{seed}"


def roster():
    jobs = {REPLAY: ("spectral", FULL, 42)}
    for readout, weight in (("spectral", FULL / 2), ("mean_max", 0), ("mean_max", FULL / 2),
                            ("spectral", 0), ("spectral", FULL), ("mean_max", FULL)):
        for seed in SEEDS:
            jobs[grid_id(readout, weight, seed)] = (readout, weight, seed)
    jobs.update({job: ("spectral", FULL, seed) for job, seed in zip(REPLAY_REPEATS, (123, 231))})
    jobs.update({job: ("spectral", FULL, seed) for job, seed in FIXED_REPLAYS.items()})
    jobs.update(WEIGHT_PROBES)
    return jobs


def checkpoint_path(output, job):
    return output / job / "experiment" / "progress.pt"


def config_for(job, hours=10):
    readout, weight, seed = roster()[job]
    config = RunConfig(dataset="atcoder", seed=seed, selection_metric="F1", session_hours=hours)
    if job in FIXED_REPLAYS:
        config = replace(config, max_epochs=40, patience=40)
    model = RevisionModelConfig(pooling=readout)
    return config, model, {**train.LOSS_WEIGHTS, "hard_negative_weight": weight}


def data_for(root):
    data = server.find_bundle(root, "atcoder")
    corpus, frames, digest = train.load_pair_data(data, require_disjoint=False)
    if digest != DATA_HASH or {k: len(v) for k, v in frames.items()} != {
            "train": 70000, "valid": 15000, "test": 15000}:
        raise ValueError("Unexpected audited AtCoder data or split counts")
    return corpus, frames


def grid_state(path, job):
    state = train._load_checkpoint(path, "cpu")
    config, model, losses = config_for(job)
    settings = dict(state["training"])
    for key in ("session_hours", "reserve_minutes", "checkpoint_minutes"):
        settings[key] = getattr(config, key)
    if (settings != asdict(config) or fingerprint(state["model_config"]) != fingerprint(asdict(model))
            or state["losses"] != losses or state["data_hash"] != DATA_HASH
            or state["implementation_hash"] != training_implementation_hash()
            or not state["complete"] or state["best_model"] is None):
        raise ValueError(f"Incompatible completed reference for {job}: {path}")
    return state


def read_references(path):
    if path is None:
        return {}
    refs = {job: (path.resolve().parent / entry).resolve()
            for job, entry in json.loads(path.read_text()).items()}
    allowed = {
        job for job, (readout, weight, _) in roster().items()
        if job not in REPLAY_JOBS and job not in WEIGHT_PROBES
        and (weight == FULL or (readout == "spectral" and weight == 0))
    }
    receipt = path.with_name("reference-sha256.json")
    hashes = json.loads(receipt.read_text()) if receipt.is_file() else {}
    for job, checkpoint in refs.items():
        if job not in allowed:
            raise ValueError(f"Unknown or ineligible archived cell: {job}")
        with checkpoint.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if job in hashes and hashes[job] != actual:
            raise ValueError(f"Reference hash mismatch: {job}")
        grid_state(checkpoint, job)
    return refs


def capture_predictions(original_predict, work, config):
    """Observe validation only. Keep the best weights under either rule and raw scores for all epochs."""
    audit = work / "validation-replay"
    audit.mkdir(exist_ok=True)

    def capture(model, frame, *args, **kwargs):
        probabilities = original_predict(model, frame, *args, **kwargs)
        cursor = train._load_checkpoint(work / "progress.pt", "cpu")
        epoch = cursor["epoch"]
        scores = audit / f"epoch-{epoch:03d}.npy"
        with scores.with_suffix(".tmp").open("wb") as stream:
            np.save(stream, probabilities, allow_pickle=False)
        scores.with_suffix(".tmp").replace(scores)
        for rule in RULES:
            decision_path = audit / f"cursor-{rule}.json"
            decision = server.usable_json(decision_path)
            if decision.get("epoch", 0) >= epoch or decision.get("stopped"):
                continue
            _, result = choose_threshold(frame.label.to_numpy(), probabilities, rule)
            secondary = RULES[1 - RULES.index(rule)]
            candidate = (result[rule], result[secondary], -epoch)
            snapshot = audit / f"selected-{rule}.pt"
            previous = train._load_checkpoint(snapshot, "cpu") if snapshot.exists() else None
            # Equality can occur when a winning snapshot reached disk before
            # its cursor. Across distinct epochs the earlier exact tie wins.
            improved = previous is None or candidate >= tuple(previous["score"])
            bad_epochs = 0 if improved else decision.get("bad_epochs", 0) + 1
            if improved:
                train.atomic_save({"score": candidate, "epoch": epoch, "valid": result,
                                   "weights": train._cpu_state(model)}, snapshot)
            write_json(decision_path, {"epoch": epoch, "bad_epochs": bad_epochs,
                                       "stopped": epoch >= config.min_epochs and bad_epochs >= config.patience})
        return probabilities
    return capture


def validation_replay(work, labels, state, *, patience=None):
    audit = work / "validation-replay"
    config = RunConfig(**state["training"])
    observed = [row["epoch"] for row in state["history"]]
    if observed != list(range(1, len(observed) + 1)) or not observed:
        raise ValueError("Expected a complete contiguous observed epoch history")
    decisions = {}
    for rule in RULES:
        best = None
        bad_epochs = 0
        secondary = RULES[1 - RULES.index(rule)]
        for epoch in observed:
            scores = np.load(audit / f"epoch-{epoch:03d}.npy", allow_pickle=False)
            _, result = choose_threshold(labels, scores, rule)
            candidate = (result[rule], result[secondary], -epoch)
            if best is None or candidate > best[0]:
                best = (candidate, epoch, result)
                bad_epochs = 0
            else:
                bad_epochs += 1
            if patience is not None and epoch >= config.min_epochs and bad_epochs >= patience:
                break
        decisions[rule] = {"selected_epoch": best[1], "validation": best[2],
                           "last_eligible_epoch": epoch,
                           "terminated_within_observed_history": (
                               epoch == config.max_epochs or
                               (patience is not None and epoch >= config.min_epochs and bad_epochs >= patience))}
    return decisions


def report_replay(work):
    state = train._load_checkpoint(work / "progress.pt", "cpu")
    if not state["history"]:
        raise ValueError("No completed validation epochs are available")
    pairs = pd.read_csv(work / "validation-replay" / "validation-pairs.csv")
    labels = pairs.label.to_numpy()
    decisions = validation_replay(work, labels, state, patience=RunConfig().patience)
    report = {"complete_training": state["complete"], "observed_epochs": len(state["history"]),
              "decisions": decisions}
    if work.parent.name in FIXED_REPLAYS:
        report["best_over_observed_budget"] = validation_replay(work, labels, state)
    write_json(work / "selection-replay.json", report)
    return report


def worker(args):
    torch.set_num_threads(4)
    install_progress()
    work = checkpoint_path(args.output, args.job).parent
    work.mkdir(parents=True, exist_ok=True)
    remaining = args.until - time.time()
    if remaining <= 120:
        raise RuntimeError("Training deadline is too close")
    config, model, losses = config_for(args.job, min(10, .75 + (remaining - 120) / 3600))
    clock = train.SessionClock(config)
    corpus, frames = data_for(args.data)
    graphs = corpus.load_graphs(pair_code_ids(frames["train"], frames["valid"]),
                                max_nodes=config.max_nodes)
    if pair_code_ids(frames["train"], frames["valid"]) - graphs.keys():
        raise ValueError("Missing training or validation graph endpoints")
    original_predict = train.predict
    if args.job in REPLAY_JOBS:
        audit = work / "validation-replay"
        audit.mkdir(exist_ok=True)
        roster_path = audit / "validation-pairs.csv"
        pairs = frames["valid"][["pair_id", "label"]].to_csv(index=False).encode()
        if roster_path.exists() and roster_path.read_bytes() != pairs:
            raise ValueError("Validation pair order changed")
        temp = roster_path.with_suffix(".tmp")
        temp.write_bytes(pairs)
        temp.replace(roster_path)
        train.predict = capture_predictions(original_predict, work, config)
    try:
        train.train_session(frames, graphs, config, model, losses, work,
                            data_hash=DATA_HASH, clock=clock, experiment_label=args.job)
    finally:
        train.predict = original_predict
    if args.job in REPLAY_JOBS and (work / "progress.pt").is_file():
        state = train._load_checkpoint(work / "progress.pt", "cpu")
        if state["history"]:
            report_replay(work)


def schedule(args, refs):
    jobs = [job for job, (readout, weight, _) in roster().items()
            if job not in refs and job not in BACKFILL and (args.include_missing_references or job == REPLAY
            or weight == FULL / 2 or (readout == "mean_max" and weight == 0))]
    if args.replay_repeats:
        jobs.extend(job for job in REPLAY_REPEATS if job not in jobs)
    jobs = [job for job in jobs if job not in REPLAY_REPEATS or args.replay_repeats]
    if args.backfill:
        jobs.extend(BACKFILL)
    if args.single_run:
        jobs = [REPLAY]
    devices = args.gpus.split(",")
    if len(set(devices)) != len(devices) or any(not x.isdigit() for x in devices):
        raise ValueError("Specify unique numeric GPU IDs")
    pending = Queue()
    for job in jobs:
        path = checkpoint_path(args.output, job)
        if path.exists() and server.usable_json(path.with_name("status.json")).get("complete"):
            continue
        pending.put(job)

    def lane(device):
        while True:
            try:
                job = pending.get_nowait()
            except Empty:
                return
            work = args.output / job
            work.mkdir(parents=True, exist_ok=True)
            if args.until - time.time() < 600:
                write_json(work / "dispatch.json", {"status": "unstarted_at_cutoff"})
                continue
            command = [sys.executable, "-u", "-m", "scripts.atcoder_final_followup", "worker",
                       "--job", job, "--data", str(args.data), "--output", str(args.output),
                       "--until", str(args.until)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS="4",
                       MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
            env["PYTHONPATH"] = str(server.ROOT)
            log = work / f"session-{time.time_ns()}.log"
            print(f"{job}: GPU {device}", flush=True)
            with log.open("wb") as stream:
                code, reason = server.watch_worker(
                    command, work=work, stream=stream, env=env,
                    deadline=time.monotonic() + args.until - time.time(), idle_seconds=1500)
            write_json(work / "dispatch.json", {"exit_code": code, "reason": reason, "log": log.name})

    print(json.dumps({"jobs": jobs, "verified_references": sorted(refs)}), flush=True)
    import fcntl
    with (args.output / ".server.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with server.gpu_telemetry(args.output, True), ThreadPoolExecutor(max_workers=len(devices)) as pool:
            list(pool.map(lane, devices))


def evaluate(args, refs):
    if not args.freeze_test:
        raise ValueError("Test evaluation requires --freeze-test after validation selection")
    corpus, frames = data_for(args.data)
    frozen = {}
    pending = []
    for job in roster():
        if job in BACKFILL:
            continue
        path = refs.get(job, checkpoint_path(args.output, job))
        if not path.is_file() or (job not in refs and
                not server.usable_json(path.with_name("status.json")).get("complete")):
            continue
        state = grid_state(path, job)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if job in (REPLAY, *REPLAY_REPEATS):
            audit = path.parent / "validation-replay"
            decisions = validation_replay(path.parent, frames["valid"].label.to_numpy(), state,
                                          patience=RunConfig(**state["training"]).patience)
            for rule, item in decisions.items():
                snapshot = audit / f"selected-{rule}.pt"
                chosen = train._load_checkpoint(snapshot, "cpu")
                if chosen["epoch"] != item["selected_epoch"] or chosen["valid"] != item["validation"]:
                    raise ValueError(f"{rule} stopped before the observed trajectory ended and its selected weights were not retained")
                if rule == "F1" and (chosen["epoch"], chosen["valid"]["Threshold"]) != (
                        state["best_epoch"], state["best_threshold"]):
                    raise ValueError("Replayed F1 decision does not match the training checkpoint")
                with snapshot.open("rb") as stream:
                    digest_weights = hashlib.file_digest(stream, "sha256").hexdigest()
                key = f"{job}_{rule}"
                frozen[key] = {"sha256": digest_weights, "parent_sha256": digest, **item}
                pending.append((key, path, snapshot))
        else:
            frozen[job] = {"sha256": digest, "epoch": state["best_epoch"],
                           "threshold": state["best_threshold"]}
            pending.append((job, path, None))
    report = args.output / "_followup"
    report.mkdir(exist_ok=True)
    frozen_path = report / f"frozen-{fingerprint(frozen)[:16]}.json"
    write_json(frozen_path, frozen)
    clock = Deadline(args.until)
    if pending:
        clock.check()
        wanted = pair_code_ids(frames["test"])
        graphs = corpus.load_graphs(wanted, max_nodes=256)
        if wanted - graphs.keys():
            raise ValueError("Missing test graph endpoints")
    for key, path, snapshot in pending:
        try:
            clock.check()
        except train.SessionBudgetReached:
            break
        state = train._load_checkpoint(path, "cpu")
        config = RunConfig(**state["training"])
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        expected = frozen[key].get("parent_sha256", frozen[key]["sha256"])
        if digest != expected:
            raise ValueError("Frozen checkpoint changed")
        if snapshot is not None:
            with snapshot.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != frozen[key]["sha256"]:
                    raise ValueError("Frozen selection weights changed")
            chosen = train._load_checkpoint(snapshot, "cpu")
            state.update(best_model=chosen["weights"], best_epoch=chosen["epoch"],
                         best_threshold=chosen["valid"]["Threshold"])
        family = key
        if snapshot is None:
            readout, weight, _ = roster()[key]
            family = f"{readout}_weight_{weight:g}"
        state.update(arm=family, identity=fingerprint({"source": state["identity"], "selection": frozen[key]}))
        # Evaluation-only shadow retains source metadata and the selected weights.
        shadow = report / "evaluation-checkpoint.pt"
        train.atomic_save(state, shadow)
        try:
            result = train.evaluate_final(shadow, frames, graphs, config, report / "scores" / key,
                                          expected_data_hash=DATA_HASH, clock=clock)
        finally:
            shadow.unlink(missing_ok=True)
        if not result.get("test"):
            break
        print(key, result["test"], flush=True)
    scores = report / "scores"
    runs = [json.loads(p.read_text()) for p in sorted(scores.glob("*/final_test.json"))
            if p.parent.name in frozen]
    grid_scores = {key for key, _, snap in pending if snap is None and (scores / key / "final_test.json").is_file()}
    comparisons = {}
    summary = report / "summary.json"
    write_json(summary, {"runs": runs, "paired_f1": comparisons})
    for readout in ("spectral", "mean_max"):
        for weight in (0, FULL / 2):
            required = {grid_id(readout, w, seed) for w in (weight, FULL) for seed in SEEDS}
            if required <= grid_scores:
                a, b = f"{readout}_weight_{weight:g}", f"{readout}_weight_{FULL:g}"
                comparisons[f"{a}_minus_full"] = paired_comparison(
                    scores, a, b, report / f"{a}_minus_full", metric="F1", clock=clock)
                write_json(summary, {"runs": runs, "paired_f1": comparisons})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "train", "worker", "replay", "evaluate"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--until", type=float)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--job", choices=roster())
    parser.add_argument("--include-missing-references", action="store_true")
    parser.add_argument("--single-run", action="store_true", help="Run the priority seed-42 reproduction alone")
    parser.add_argument("--replay-repeats", action="store_true", help="Backfill with seed-123/231 replay if time permits")
    parser.add_argument("--backfill", action="store_true", help="Queue validation-only fixed-budget replays and weight probes")
    parser.add_argument("--freeze-test", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.command == "replay":
        if args.job not in REPLAY_JOBS:
            parser.error("Replay requires a registered selection-replay job")
        print(json.dumps(report_replay(checkpoint_path(args.output, args.job).parent), indent=2))
        return
    if args.data is None:
        parser.error("--data is required")
    args.data = args.data.resolve()
    if args.command in {"train", "worker"} and args.until is None:
        parser.error("--until must be an absolute UTC Unix timestamp")
    if args.command == "worker":
        if not args.job or not torch.cuda.is_available():
            parser.error("Worker requires a registered job and one CUDA device")
        worker(args)
        return
    refs = read_references(args.references)
    if args.command == "verify":
        _, frames = data_for(args.data)
        assert set(frames["valid"].label) == {0, 1}
        for job in roster():
            config, model, losses = config_for(job)
            assert losses["hard_negative_weight"] == roster()[job][1]
            print(job, model.pooling, config.seed, losses["hard_negative_weight"],
                  "archived" if job in refs else "unrestored", refs.get(job, checkpoint_path(args.output, job)))
        for rule in RULES:
            threshold, result = choose_threshold([0, 1], [.25, .75], rule)
            assert threshold == .75 and result[rule] == 1
    elif args.command == "train":
        args.output.mkdir(parents=True, exist_ok=True)
        schedule(args, refs)
    else:
        evaluate(args, refs)


if __name__ == "__main__":
    main()
