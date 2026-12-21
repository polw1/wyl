from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .data.tokenization import PAD, UNK, normalize_input, tokenize
else:
    from data.tokenization import PAD, UNK, normalize_input, tokenize

DEFAULT = Path(__file__).parent / "checkpoints" / "v0.pt"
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


def encode(weights, x):
    letters = F.embedding(x, weights["letters"], padding_idx=PAD).transpose(1, 2)
    lengths = x.ne(PAD).sum(1)
    blocks = [pool(letters, lengths, weights[f"conv{k}"]) for k in WINDOWS]
    z = F.linear(torch.cat(blocks, dim=1), weights["projection"])
    return F.layer_norm(z, (LATENT,))


def classify(weights, z):
    return F.linear(z, weights["output"])


def create(characters, languages, device):
    cnn = create_cnn(characters, languages, device)
    position = nn.Embedding(3, LATENT)
    nn.init.normal_(position.weight, std=0.02)
    block = nn.TransformerEncoderLayer(
        LATENT, 2, 128, dropout=0.0, activation="gelu", batch_first=True
    )
    correction = nn.Linear(2 * LATENT, languages, bias=False)
    nn.init.zeros_(correction.weight)
    return nn.ModuleDict(
        {"cnn": cnn, "position": position, "block": block, "correction": correction}
    ).to(device)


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
    phrase = encode(cnn, x.to(device))
    features = encode(cnn, words.to(device)).view(-1, 3, LATENT)
    context = weights["block"](features + weights["position"].weight).mean(1)
    correction = weights["correction"](torch.cat((phrase, context), 1))
    return classify(cnn, phrase) + correction, phrase


def load_checkpoint(path=DEFAULT, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    vocab = checkpoint["vocabulary"]
    factory = create if checkpoint.get("architecture") == "V0" else create_cnn
    weights = factory(len(vocab["tokens"]), len(vocab["languages"]), device)
    weights.load_state_dict(checkpoint["weights"])
    return weights.eval(), vocab


@torch.inference_mode()
def predict(weights, vocab, text):
    tokens = vocab["tokens"]
    if "cnn" in weights:
        words = normalize_input(text).split()
        total = 0
        for start in range(0, len(words) - 2, 128):
            windows = [
                torch.tensor([tokens.get(ch, UNK) for ch in " ".join(words[i : i + 3])])
                for i in range(start, min(start + 128, len(words) - 2))
            ]
            x = nn.utils.rnn.pad_sequence(windows, batch_first=True)
            logits, _ = forward(weights, x, tokens[" "])
            total = total + logits.sum(0)
        scores = (total / (len(words) - 2)).softmax(0).tolist()
    else:
        x = torch.tensor([tokenize(text, tokens)], device=weights["letters"].device)
        scores = classify(weights, encode(weights, x)).softmax(1)[0].tolist()
    return sorted(
        zip(vocab["languages"], scores, strict=True),
        key=lambda item: item[1],
        reverse=True,
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Identify the language of three or more words."
    )
    parser.add_argument("text")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT,
    )
    args = parser.parse_args()
    weights, vocab = load_checkpoint(args.checkpoint)
    try:
        results = predict(weights, vocab, args.text)
    except ValueError as error:
        parser.error(str(error))
    for code, score in results[:3]:
        print(f"{code}  {vocab['languages'][code]}  {score:.2%}")


if __name__ == "__main__":
    main()
