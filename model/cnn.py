"""Shared convolutional encoder and language classifier."""

import torch
from torch import nn
from torch.nn import functional as F

from .ngrams import embed
from . import PAD

WINDOWS = (2, 3, 5)
DIM = 32
CHANNELS = 64
LATENT = 64


def create_cnn(characters, languages, device):
    weights = nn.ParameterDict()
    weights["letters"] = nn.Parameter(torch.randn(characters, DIM) * 0.1)
    with torch.no_grad():
        weights["letters"][PAD].zero_()
    for k in WINDOWS:
        weights[f"conv{k}"] = nn.Parameter(torch.empty(CHANNELS, DIM, k))
    weights["projection"] = nn.Parameter(
        torch.empty(LATENT, 2 * CHANNELS * len(WINDOWS))
    )
    weights["output"] = nn.Parameter(torch.empty(languages, LATENT))
    for name, weight in weights.items():
        if name != "letters":
            nn.init.xavier_uniform_(weight)
    return weights.to(device)


def pool(letters, lengths, kernel):
    values = F.gelu(F.conv1d(letters, kernel))
    # Exclude windows that touch padding from both reductions.
    counts = lengths[:, None, None] - kernel.size(-1) + 1
    valid = torch.arange(values.size(-1), device=letters.device) < counts
    mean = (values * valid).sum(-1) / counts.squeeze(-1)
    maximum = values.masked_fill(~valid, -torch.inf).amax(-1)
    return torch.cat((mean, maximum), dim=1)


def encode(weights, x, *, space=None):
    table = weights["letters"]
    vectors = (
        F.embedding(x, table, padding_idx=PAD)
        if space is None
        else embed(table, x, space)
    )
    letters = vectors.transpose(1, 2)
    lengths = x.ne(PAD).sum(1)
    blocks = [pool(letters, lengths, weights[f"conv{k}"]) for k in WINDOWS]
    z = F.linear(torch.cat(blocks, dim=1), weights["projection"])
    return F.layer_norm(z, (LATENT,))


def classify(weights, z):
    return F.linear(z, weights["output"])
