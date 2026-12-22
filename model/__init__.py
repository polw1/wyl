"""Functional inference for the three published WYL architectures."""

from pathlib import Path
import torch
from torch import nn

if __package__ == "model":
    from data.tokenization import PAD, UNK, normalize_input, tokenize
else:
    from ..data.tokenization import PAD, UNK, normalize_input, tokenize

from .cnn import classify, create_cnn, encode
from . import transformer

DIRECTORY = Path(__file__).resolve().parents[1] / "checkpoints"
CHECKPOINTS = {
    "cnn": DIRECTORY / "epoch-10.pt",
    "v0": DIRECTORY / "v0.pt",
    "v1.2": DIRECTORY / "v1.2.pt",
}
DEFAULT = CHECKPOINTS["v1.2"]


def create(characters, languages, device, *, architecture="V1.2"):
    if architecture == "CNN":
        return create_cnn(characters, languages, device)
    return transformer.create(characters, languages, device, architecture=architecture)


def forward(weights, x, space):
    if "cnn" in weights:
        return transformer.forward(weights, x, space)
    phrase = encode(weights, x.to(weights["letters"].device))
    return classify(weights, phrase), phrase


def load_checkpoint(path=DEFAULT, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    vocab = checkpoint["vocabulary"]
    architecture = checkpoint.get("architecture", "CNN")
    weights = create(
        len(vocab["tokens"]), len(vocab["languages"]), device, architecture=architecture
    )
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
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--model", choices=CHECKPOINTS, default="v1.2")
    choice.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    weights, vocab = load_checkpoint(args.checkpoint or CHECKPOINTS[args.model])
    try:
        results = predict(weights, vocab, args.text)
    except ValueError as error:
        parser.error(str(error))
    for code, score in results[:3]:
        print(f"{code}  {vocab['languages'][code]}  {score:.2%}")
