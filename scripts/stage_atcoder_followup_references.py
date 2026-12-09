"""Prepare and verify the completed weight-grid references for the final lease."""
import argparse
import hashlib
from pathlib import Path
import shutil
from zipfile import ZipFile

from scripts.atcoder_final_followup import FULL, SEEDS, grid_id, grid_state, write_json


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, help="Persistent output from the completed B300 batch")
    parser.add_argument("--phase06", type=Path, help="Trusted local confirmation ZIPs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    refs, digests = {}, {}
    for seed in SEEDS:
        for readout, weight, source in (
            ("spectral", FULL, f"atcoder_full_seed{seed}_f1_confirmation_v1"),
            ("spectral", 0, f"atcoder_without_hard_negative_seed{seed}_f1_v1"),
            ("mean_max", FULL, f"atcoder_mean_max_seed{seed}_full_objective_v1"),
        ):
            job = grid_id(readout, weight, seed)
            matches = list((args.previous / source).rglob("progress.pt")) if args.previous else []
            if len(matches) > 1:
                raise ValueError(f"{source}: ambiguous checkpoints")
            original = matches[0] if matches else None
            if original is None and readout == "spectral" and weight == FULL and args.phase06:
                archive = args.phase06 / f"{source}_complete.zip"
                if archive.is_file():
                    target = args.output / f"{source}.pt"
                    with ZipFile(archive) as z:
                        members = [n for n in z.namelist() if n.endswith("/progress.pt")]
                        if len(members) != 1:
                            raise ValueError(f"{archive}: expected one checkpoint")
                        temp = target.with_suffix(".tmp")
                        with z.open(members[0]) as src, temp.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        grid_state(temp, job)
                        if target.exists() and sha256(target) != sha256(temp):
                            raise ValueError(f"Existing checkpoint differs: {target}")
                        temp.replace(target)
                    original = target
            if original is not None:
                grid_state(original, job)
                refs[job] = str(original.resolve())
                digests[job] = sha256(original)
                print(job, "verified", flush=True)
            else:
                print(job, "missing", flush=True)
    write_json(args.output / "references.json", refs)
    write_json(args.output / "reference-sha256.json", digests)


if __name__ == "__main__":
    main()
