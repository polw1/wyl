"""Export WYL inference weights with the original character and language order."""

import argparse
from pathlib import Path

import torch

if __package__:
    from .model import DEFAULT, create
else:
    from model import DEFAULT, create


def legacy_checkpoint(state):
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
    return checkpoint, DEFAULT.with_name(f"epoch-{epoch:02d}.pt")


def export(source, destination=None):
    state = torch.load(source, weights_only=True, map_location="cpu")
    if "experimento" not in state:
        checkpoint, default = legacy_checkpoint(state)
    else:
        checkpoint = hybrid_checkpoint(state)
        default = DEFAULT.with_name(checkpoint["architecture"].lower() + ".pt")
    with (destination or default).open("xb") as f:
        torch.save(checkpoint, f)


def hybrid_checkpoint(state):
    cfg = state["experimento"]
    if cfg["variante"] == "V0":
        architecture = "V0"
    elif (
        cfg["variante"] == "V1"
        and state["plano"]["versao"] == "1.2"
        and cfg["consulta"]
        == {"ordens": [1, 2, 3, 4], "largura": 8, "base": 257, "modulo": 10509}
    ):
        architecture = "V1.2"
    else:
        raise ValueError("Unsupported character encoding or release")
    vocab = state["vocabulario"]
    labels = sorted(vocab["idiomas"].items(), key=lambda item: item[1]["id"])
    languages = {k: r["nome"] for k, r in labels}
    tokens = {k: i for k, i in vocab["tokens"].items() if i < labels[0][1]["id"]}
    names = {
        "letras": "letters",
        "projecao": "projection",
        "saida": "output",
        "pos": "position",
        "bloco": "block",
        "correcao": "correction",
    }
    weights = {
        ".".join(names.get(k, k) for k in key.split(".")): value
        for key, value in state["pesos"].items()
    }
    create(
        len(tokens), len(languages), "cpu", architecture=architecture
    ).load_state_dict(weights)
    return {
        "architecture": architecture,
        "step": state["passos"],
        "alpha": state["plano"]["alfa"],
        "weights": weights,
        "vocabulary": {"tokens": tokens, "languages": languages},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and len(args.sources) != 1:
        parser.error("--output requires one source")
    for source in args.sources:
        export(source, args.output)
