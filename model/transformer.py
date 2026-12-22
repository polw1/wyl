"""Contextual correction for three word vectors."""

import torch
from torch import nn

from . import PAD
from .cnn import LATENT, classify, create_cnn, encode


def create(characters, languages, device, *, architecture="V0"):
    if architecture not in ("V0", "V1.2"):
        raise ValueError(f"Unsupported hybrid architecture: {architecture}")
    cnn = create_cnn(characters, languages, device)
    position = nn.Embedding(3, LATENT)
    nn.init.normal_(position.weight, std=0.02)
    block = nn.TransformerEncoderLayer(
        LATENT, 2, 128, dropout=0.0, activation="gelu", batch_first=True
    )
    correction = nn.Linear(2 * LATENT, languages, bias=False)
    nn.init.zeros_(correction.weight)
    weights = nn.ModuleDict(
        {"cnn": cnn, "position": position, "block": block, "correction": correction}
    ).to(device)
    weights.architecture = architecture
    return weights


def split_words(x, space):
    groups = x.eq(space).long().cumsum(1)
    if not (groups[:, -1] == 2).all():
        raise ValueError("Each window must contain three words")
    i, j = torch.where((x != space) & (x != PAD))
    row = i * 3 + groups[i, j]
    lengths = torch.bincount(row, minlength=len(x) * 3)
    if not lengths.min():
        raise ValueError("Empty word")
    pos = torch.arange(len(row), device=x.device) - (lengths.cumsum(0) - lengths)[row]
    # Two spaces on each side let a five-character filter read one-letter words.
    mask = (
        torch.arange(int(lengths.max()) + 4, device=x.device)[None, :]
        < lengths[:, None] + 4
    )
    words = mask.long() * space
    words[row, pos + 2] = x[i, j]
    return words


def forward(weights, x, space):
    cnn = weights["cnn"]
    device = cnn["letters"].device
    words = split_words(x, space)
    boundary = space if weights.architecture == "V1.2" else None
    phrase = encode(cnn, x.to(device), space=boundary)
    features = encode(cnn, words.to(device), space=boundary).view(-1, 3, LATENT)
    context = weights["block"](features + weights["position"].weight).mean(1)
    correction = weights["correction"](torch.cat((phrase, context), 1))
    return classify(cnn, phrase) + correction, phrase
