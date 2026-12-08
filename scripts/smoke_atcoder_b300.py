"""Check real AtCoder input packing and one optimizer step in both modes."""
import argparse
from pathlib import Path

import torch

from scripts.evaluate_atcoder_b300 import DATA_HASH
from scripts.revision_fast_inputs import install_fast_inputs
from spectral_code.revision import batching
from spectral_code.revision.data import pair_code_ids
from spectral_code.revision.model import RevisionModelConfig, RevisionPairModel, canonical_spectra_loss
from spectral_code.revision.numerics import optimizer_group
from spectral_code.revision.training import RunConfig, _loader, arm_settings, load_pair_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    corpus, frames, digest = load_pair_data(args.data, require_disjoint=False)
    if digest != DATA_HASH:
        raise ValueError("Unexpected AtCoder support")
    rows = frames["train"].sample(n=128, random_state=9173).reset_index(drop=True)
    config = RunConfig(dataset="atcoder", selection_metric="F1")
    graphs = corpus.load_graphs(pair_code_ids(rows), max_nodes=config.max_nodes)
    device = torch.device("cuda")
    for arm in ("mean_max", "mean_max_classification_only"):
        changes, weights = arm_settings(arm)
        original_pack = batching.pack_graphs
        outputs = []
        for fast in (False, True):
            if fast:
                install_fast_inputs(trim_right_padding=False)
            try:
                torch.manual_seed(42)
                model = RevisionPairModel(RevisionModelConfig(**changes)).to(device)
                group = list(_loader(rows, graphs, config))
                optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
                scaler = torch.amp.GradScaler("cuda", enabled=config.amp)
                optimizer_group(model, optimizer, scaler, group, config=config, device=device,
                                losses=weights, loss_function=canonical_spectra_loss,
                                positive_class_weight=1.0)
                outputs.append(torch.cat([p.detach().flatten().cpu() for p in model.parameters()]))
                if not torch.isfinite(outputs[-1]).all():
                    raise FloatingPointError(f"Nonfinite updated parameters: {arm}, fast={fast}")
                print(arm, "fast" if fast else "standard", "optimizer step OK", flush=True)
            finally:
                batching.pack_graphs = original_pack
        torch.testing.assert_close(outputs[0], outputs[1], rtol=1e-4, atol=1e-6)


if __name__ == "__main__":
    main()
