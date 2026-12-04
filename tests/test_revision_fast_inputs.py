import numpy as np
import torch

from scripts.revision_fast_inputs import install_fast_inputs
from spectral_code.revision import batching, transformer
from spectral_code.revision.data import CanonicalGraph


def test_fast_inputs_keep_graph_tensors_and_real_tokens(monkeypatch):
    monkeypatch.setattr(batching, "pack_graphs", batching.pack_graphs)
    monkeypatch.setattr(transformer.TokenCorpus, "_batch", transformer.TokenCorpus._batch)
    graph = CanonicalGraph("a", "java", np.arange(6), np.tile(np.arange(6)[:, None], (1, 4)),
                           np.array([4, 9]), (np.array([[0, 3], [3, 5], [0, 3]]),
                                             np.empty((0, 2), dtype=int),
                                             np.array([[1, 1]])), {})
    expected = batching.pack_graphs([graph, graph], 4)
    mask = np.array([[1] * 9 + [0] * 23, [1] * 4 + [0] * 28])
    corpus = transformer.TokenCorpus(np.arange(64).reshape(2, 32), mask, ["a", "b"], [0, 1])
    original = corpus._batch([1, 0])
    install_fast_inputs(trim_right_padding=True)
    actual = batching.pack_graphs([graph, graph], 4)
    for field in expected.__dataclass_fields__:
        assert torch.equal(getattr(expected, field), getattr(actual, field))
    compact = corpus._batch([1, 0])
    assert compact.inputs["input_ids"].shape == (2, 16)
    for name in original.inputs:
        assert torch.equal(compact.inputs[name], original.inputs[name][:, :16])
    assert torch.equal(compact.tasks, original.tasks)
