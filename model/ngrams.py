"""Character n-grams, using the original embedding table."""

import torch
from torch.nn import functional as F
from . import PAD, UNK


def indices(x, space, buckets=10509):
    """Yield one index per character for each order from one through four."""
    yield x
    rolling = x
    valid = (x > UNK) & (x != space)
    for offset in range(1, 4):
        previous = F.pad(x[:, :-offset], (offset, 0))[:, : x.size(1)]
        valid = valid & (previous > UNK) & (previous != space)
        rolling = (rolling + previous * pow(257, offset, buckets)) % buckets
        # Reserve padding, unknown and space. At boundaries reuse the character ID.
        row = rolling + 2
        yield torch.where(valid, row + (row >= space), x)


def embed(table, x, space):
    # The released vocabulary leaves 10,509 rows after the three reserved IDs.
    return torch.cat(
        [
            F.embedding(ids, block, padding_idx=PAD)
            for ids, block in zip(
                indices(x, space, table.size(0) - 3), table.chunk(4, 1), strict=True
            )
        ],
        dim=2,
    )
