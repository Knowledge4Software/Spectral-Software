"""Freeze and evaluate the registered AtCoder cells without optimizer updates."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from scripts.run_atcoder_b300 import BCE, HARD_NEGATIVE, MEAN_MAX, SEEDS
from spectral_code.revision.data import pair_code_ids
from spectral_code.revision.screening import INPUT_V2_HASH, comparison_implementation_hash
from spectral_code.revision.statistics import paired_comparison
from spectral_code.revision.training import (
    RunConfig, SessionBudgetReached, _load_checkpoint, arm_settings, evaluate_final, load_pair_data,
)

DATA_HASH = "787cd8526f68728f416d5109bb3a809f6c30b964cb915dad31c889600b3e0247"
SPECTRAL = {arm: tuple(f"atcoder_{arm}_seed{s}_f1_confirmation_v1" for s in SEEDS)
            for arm in ("full", "classification_only")}
ROSTER = {**SPECTRAL, "mean_max_classification_only": BCE, "mean_max": MEAN_MAX,
          "without_hard_negative": HARD_NEGATIVE}


class Deadline:
    def __init__(self, timestamp):
        self.timestamp = timestamp

    def check(self):
        if self.timestamp and time.time() >= self.timestamp:
            raise SessionBudgetReached("Evaluation deadline reached")


def validate(state, arm, seed):
    config = RunConfig(**state["training"])
    reference = RunConfig(dataset="atcoder", seed=seed, selection_metric="F1")
    adjustable = {"session_hours", "reserve_minutes", "checkpoint_minutes"}
    if any(value != getattr(reference, key) for key, value in vars(config).items()
           if key not in adjustable):
        raise ValueError(f"{arm}/{seed}: unexpected schedule or selection protocol")
    if (state["data_hash"] != DATA_HASH or state["arm"] != arm
            or comparison_implementation_hash(state) != INPUT_V2_HASH):
        raise ValueError(f"{arm}/{seed}: support, arm or implementation mismatch")
    changes, weights = arm_settings(arm)
    if state["losses"] != weights or any(state["model_config"][k] != v for k, v in changes.items()):
        raise ValueError(f"{arm}/{seed}: unexpected model or objective")
    return config


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def frozen_jobs(training):
    for arm in ("mean_max_classification_only", "mean_max", "without_hard_negative", "classification_only", "full"):
        jobs = ROSTER[arm]
        seeds = (231, 42, 123) if arm == "without_hard_negative" else SEEDS
        for job, seed in zip(jobs, seeds, strict=True):
            matches = list((training / job).rglob("progress.pt"))
            if not matches:
                continue
            if len(matches) != 1:
                raise ValueError(f"{job}: ambiguous checkpoint paths")
            path = matches[0]
            state = _load_checkpoint(path, "cpu")
            validate(state, arm, seed)
            if state["complete"] and state["best_model"] is not None:
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                yield {"job": job, "arm": arm, "seed": seed, "path": str(path.resolve()),
                       "sha256": digest, "identity": state["identity"],
                       "epoch": state["best_epoch"], "threshold": state["best_threshold"]}


def analyze(output, deadline):
    contrasts = {
        "spectral_minus_meanmax_bce": ("classification_only", "mean_max_classification_only"),
        "spectral_minus_meanmax_full": ("full", "mean_max"),
        "bce_minus_full_meanmax": ("mean_max_classification_only", "mean_max"),
        "bce_minus_full_spectral": ("classification_only", "full"),
        "no_hard_negative_minus_full": ("without_hard_negative", "full"),
    }
    source = output / "scores"
    seeds = {}
    per_seed = []
    for path in sorted(source.glob("*/final_test.json")):
        result = json.loads(path.read_text())
        seeds.setdefault(result["arm"], set()).add(result["seed"])
        predictions = pd.read_csv(path.with_name("test_predictions.csv.gz"), float_precision="round_trip")
        per_seed.append({"arm": result["arm"], "seed": result["seed"], **result["test"],
                         "Brier": float(np.mean((predictions.probability - predictions.label) ** 2))})
    report = {}
    for key, (a, b) in contrasts.items():
        if seeds.get(a) == seeds.get(b) == set(SEEDS):
            report[key] = paired_comparison(source, a, b, output / key, metric="F1", clock=deadline)
    bce, full = "spectral_minus_meanmax_bce", "spectral_minus_meanmax_full"
    if all(report.get(key, {}).get("valid_repetitions") == 2000 for key in (bce, full)):
        draws = [pd.read_csv(output / key / "bootstrap_differences.csv").iloc[:, 0] for key in (bce, full)]
        report["interaction"] = {
            "direction": "(spectral - mean/max) under BCE minus the same contrast under full loss",
            "difference": report[bce]["difference_a_minus_b"] - report[full]["difference_a_minus_b"],
            "ci95_percentile": np.quantile(draws[0] - draws[1], [.025, .975]).tolist(),
        }
    required = {
        "spectral_objective": ("bce_minus_full_spectral",),
        "bce_readout": ("spectral_minus_meanmax_bce",),
        "atcoder_factorial": ("spectral_minus_meanmax_bce", "spectral_minus_meanmax_full",
                             "bce_minus_full_meanmax", "bce_minus_full_spectral", "interaction"),
        "hard_negative": ("no_hard_negative_minus_full",),
    }
    ready = {name: all(key in report and report[key].get("status") != "incomplete_session_budget"
                       for key in keys) for name, keys in required.items()}
    write_json(output / "paper-readiness.json", {
        "ready_to_report": ready,
        "evaluated_seeds": {arm: sorted(seeds.get(arm, set())) for arm in ROSTER},
        "required_seeds": list(SEEDS),
    })
    write_json(output / "summary.json", {"per_seed": per_seed, "paired_f1": report})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "training", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--prior-spectral", type=Path, help="Verified original frozen spectral prediction export")
    parser.add_argument("--until", type=float, help="UTC Unix timestamp for ending evaluation")
    parser.add_argument("--audit-only", action="store_true", help="Check restored checkpoints without loading test data")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    deadline = Deadline(args.until)
    records = list(frozen_jobs(args.training))
    write_json(args.output / ("checkpoint-audit.json" if args.audit_only else "frozen-roster.json"), records)
    if args.prior_spectral:
        for arm, jobs in SPECTRAL.items():
            for seed, job in zip(SEEDS, jobs, strict=True):
                prior = args.prior_spectral / job
                result = json.loads((prior / "final_test.json").read_text())
                if (result["arm"], result["seed"], result["data_hash"], result["pair_counts"]["test"],
                    result["protocol"]["selection_metric"]) != (arm, seed, DATA_HASH, 15000, "F1"):
                    raise ValueError(f"Unexpected prior spectral result: {job}")
                if not (prior / "test_predictions.csv.gz").is_file():
                    raise FileNotFoundError(f"Missing prior predictions: {job}")
                if args.audit_only:
                    continue
                target = args.output / "scores" / job
                target.mkdir(parents=True, exist_ok=True)
                for name in ("final_test.json", "test_predictions.csv.gz"):
                    saved = target / name
                    if saved.exists() and saved.read_bytes() != (prior / name).read_bytes():
                        raise ValueError(f"Conflicting prior export: {saved}")
                    shutil.copyfile(prior / name, saved)
        records = [r for r in records if r["arm"] not in SPECTRAL]
    if args.audit_only:
        print(json.dumps(records, indent=2))
        return
    if not torch.cuda.is_available():
        parser.error("CUDA required for checkpoint inference")
    if records:
        deadline.check()
        corpus, frames, digest = load_pair_data(args.data, require_disjoint=False)
        if digest != DATA_HASH or len(frames["test"]) != 15000:
            raise ValueError("Unexpected audited AtCoder support")
        wanted = pair_code_ids(frames["test"])
        graphs = corpus.load_graphs(wanted, max_nodes=256)
        if wanted - graphs.keys():
            raise ValueError("Missing test graph endpoints")
        for record in records:
            try:
                deadline.check()
            except SessionBudgetReached:
                break
            checkpoint = Path(record["path"])
            with checkpoint.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
                    raise ValueError("Checkpoint changed after roster freeze")
            state = _load_checkpoint(checkpoint, "cpu")
            config = validate(state, record["arm"], record["seed"])
            del state
            result = evaluate_final(checkpoint, frames, graphs, config,
                                    args.output / "scores" / record["job"],
                                    expected_data_hash=digest, clock=deadline)
            if "test" not in result:
                break
            print(record["job"], result["test"], flush=True)
    analyze(args.output, deadline)


if __name__ == "__main__":
    main()
