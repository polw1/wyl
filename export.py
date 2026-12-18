"""Export a completed training checkpoint without optimizer state or local paths."""

import argparse
from pathlib import Path

import torch


def export(source):
    state = torch.load(source, weights_only=True, map_location="cpu")
    if (
        state["alfa"] != 0.7
        or state["inicio"]
        or state["epoca"] < 1
        or state["variante"] != "conv_focal_sigreg"
    ):
        raise ValueError("Expected a completed epoch with alpha 0.7")
    names = {"letras": "letters", "projecao": "projection", "saida": "output"}
    vocab = state["vocabulario"]
    labels = sorted(vocab["idiomas"].items(), key=lambda item: item[1]["id"])
    languages = {k: r["nome"] for k, r in labels}
    tokens = {k: i for k, i in vocab["tokens"].items() if i < labels[0][1]["id"]}
    result = state["validacoes"][-1]
    epoch = state["epoca"]
    checkpoint = {
        "epoch": epoch,
        "alpha": state["alfa"],
        "weights": {names.get(k, k): v for k, v in state["pesos"].items()},
        "vocabulary": {"tokens": tokens, "languages": languages},
        "validation": {
            "nll": result["nll"],
            "macro_f1": result["f1_macro"],
            "confusion": result["confusao"],
        },
    }
    path = Path(__file__).parent / "checkpoints" / f"epoch-{epoch:02d}.pt"
    with path.open("xb") as f:
        torch.save(checkpoint, f)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs="+")
    for source in parser.parse_args().files:
        export(source)
