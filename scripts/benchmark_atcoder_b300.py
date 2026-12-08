"""Compare resident-input AtCoder spectral and mean/max forward cost."""
import argparse
from pathlib import Path

import torch

from scripts.evaluate_atcoder_b300 import DATA_HASH, validate
from spectral_code.revision.benchmark import benchmark_checkpoint
from spectral_code.revision.data import pair_code_ids
from spectral_code.revision.model import RevisionModelConfig, RevisionPairModel
from spectral_code.revision.training import _load_checkpoint, load_pair_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "spectral", "meanmax", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    corpus, frames, digest = load_pair_data(args.data, require_disjoint=False)
    if digest != DATA_HASH:
        raise ValueError("Unexpected AtCoder support")
    rows = frames["test"].sample(n=256, random_state=9173).reset_index(drop=True)
    graphs = corpus.load_graphs(pair_code_ids(rows), max_nodes=256)
    for arm, path in (("classification_only", args.spectral),
                      ("mean_max_classification_only", args.meanmax)):
        state = _load_checkpoint(path, "cpu")
        config = validate(state, arm, 42)
        if not state["complete"]:
            raise ValueError("Timing requires two completed checkpoints")
        del state
        result = benchmark_checkpoint(path, rows, graphs, config, args.output / f"{arm}.json",
                                      model_factory=RevisionPairModel, model_config_factory=RevisionModelConfig)
        print(arm, result["inference"], flush=True)


if __name__ == "__main__":
    main()
