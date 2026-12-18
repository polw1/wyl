import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .data.tokenization import PAD, tokenize
else:
    from data.tokenization import PAD, tokenize

WINDOWS = (2, 3, 5)
DIM = 32
CHANNELS = 64
LATENT = 64


def create(characters, languages, device):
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


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    vocab = checkpoint["vocabulary"]
    weights = create(len(vocab["tokens"]), len(vocab["languages"]), device)
    weights.load_state_dict(checkpoint["weights"])
    return weights.eval(), vocab


@torch.inference_mode()
def predict(weights, vocab, text):
    ids = tokenize(text, vocab["tokens"])
    x = torch.tensor([ids], device=weights["letters"].device)
    scores = classify(weights, encode(weights, x)).softmax(1)[0].tolist()
    return sorted(
        zip(vocab["languages"], scores), key=lambda item: item[1], reverse=True
    )


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Identify the language of three or more words."
    )
    parser.add_argument("text")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).parent / "checkpoints" / "epoch-07.pt",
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
