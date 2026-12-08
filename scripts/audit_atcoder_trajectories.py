"""Compare saved AtCoder loss trajectories and settings without training."""
import argparse
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile
import shutil

from spectral_code.revision.training import _load_checkpoint


def inspect(path):
    if path.suffix == ".zip":
        with tempfile.TemporaryDirectory() as work, ZipFile(path) as archive:
            members = [name for name in archive.namelist() if Path(name).name == "progress.pt"]
            if len(members) != 1:
                raise ValueError(f"{path}: expected exactly one progress.pt")
            local = Path(work) / "progress.pt"
            with archive.open(members[0]) as source, local.open("wb") as target:
                shutil.copyfileobj(source, target)
            return inspect(local)
    state = _load_checkpoint(path, "cpu")
    keys = ("identity", "implementation_hash", "data_hash", "arm", "training",
            "model_config", "losses", "best_epoch", "best_threshold", "best_valid",
            "numerical_policy", "numerical_events", "complete", "gpu", "torch_version")
    return {key: state.get(key) for key in keys} | {"history": state.get("history", [])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--earlier", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    earlier, confirmation = inspect(args.earlier), inspect(args.confirmation)
    if any((r["arm"], r["training"]["dataset"], r["training"]["seed"]) != ("full", "atcoder", 42)
           for r in (earlier, confirmation)):
        raise ValueError("Both inputs must be the AtCoder spectral full-objective seed-42 checkpoints")
    fields = ("implementation_hash", "data_hash", "training", "model_config", "losses",
              "numerical_policy", "gpu", "torch_version")
    differences = {k: {"earlier": earlier[k], "confirmation": confirmation[k]}
                   for k in fields if earlier[k] != confirmation[k]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "differences": differences, "earlier": earlier, "confirmation": confirmation,
        "scope": "Saved settings and histories from separate runs; no causal isolation",
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
