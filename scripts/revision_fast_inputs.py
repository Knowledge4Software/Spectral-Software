"""Batch optimizations applied by the server runner after notebook bootstrap."""
import numpy as np
import torch


def install_fast_inputs(*, trim_right_padding):
    from spectral_code.revision import batching

    def pack_graphs(graphs, max_nodes):
        size = len(graphs)
        canonical = np.zeros((size, max_nodes), dtype=np.int64)
        lexical = np.zeros((size, max_nodes, graphs[0].lexical_ids.shape[1]), dtype=np.int64)
        source = np.empty((size, graphs[0].source_lexical_ids.shape[0]), dtype=np.int64)
        mask = np.zeros((size, max_nodes), dtype=np.bool_)
        edges = np.zeros((size, 3, max_nodes, max_nodes), dtype=np.float32)
        for index, graph in enumerate(graphs):
            count = min(max_nodes, graph.node_count)
            canonical[index, :count] = graph.canonical_ids[:count]
            lexical[index, :count] = graph.lexical_ids[:count]
            source[index] = graph.source_lexical_ids
            mask[index, :count] = True
            for relation, links in enumerate(graph.edges):
                if len(links):
                    valid = links[(links[:, 0] < count) & (links[:, 1] < count)]
                    edges[index, relation, valid[:, 0], valid[:, 1]] = 1.0
        return batching.CanonicalGraphBatch(
            *(torch.from_numpy(array) for array in (canonical, lexical, source, mask, edges))
        )

    batching.pack_graphs = pack_graphs
    if trim_right_padding:
        from spectral_code.revision.transformer import TokenBatch, TokenCorpus

        def compact_batch(self, rows):
            rows = np.asarray(rows)
            masks = self.masks[rows]
            # Keep all real tokens and round up to a multiple of eight.
            width = max(8, (int(masks.sum(axis=1).max()) + 7) // 8 * 8)
            return TokenBatch(
                {"input_ids": torch.from_numpy(self.tokens[rows, :width]).long(),
                 "attention_mask": torch.from_numpy(masks[:, :width].astype(np.int64))},
                torch.from_numpy(self.tasks[rows]),
            )

        TokenCorpus._batch = compact_batch
