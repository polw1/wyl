"""Convert the original WYL training and validation Parquets to the English schema."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

import duckdb
import torch


def prepare(source, destination, training=None):
    checkpoint = Path(__file__).parent / "checkpoints/v0.pt"
    vocab = torch.load(checkpoint, map_location="cpu", weights_only=True)["vocabulary"]
    original = json.loads((source / "vocabulario.json").read_text(encoding="utf-8"))
    labels = sorted(original["idiomas"], key=lambda c: original["idiomas"][c]["id"])
    tokens = {k: v for k, v in original["tokens"].items() if v < len(vocab["tokens"])}
    if labels != list(vocab["languages"]) or tokens != vocab["tokens"]:
        raise ValueError("Language order or token IDs do not match the checkpoint")
    if training:
        manifest = json.loads((training / "manifesto.json").read_text(encoding="utf-8"))
        for path, expected in (
            (source / "vocabulario.json", manifest["vocabulario"]),
            (training / "treino.parquet", manifest["hashes"]["treino.parquet"]),
        ):
            with path.open("rb") as f:
                if file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(f"Curated training data mismatch in {path.name}")
    destination.mkdir()
    with duckdb.connect(config={"threads": 2}) as db:
        for name, split in (("treino", "train"), ("validacao", "validation")):
            db.execute(
                """COPY (SELECT ids, classes, frequencias AS frequencies
                    FROM read_parquet($1)) TO $2 (FORMAT parquet, COMPRESSION zstd)""",
                [
                    str(
                        (training if training and split == "train" else source)
                        / f"{name}.parquet"
                    ),
                    str(destination / f"{split}.parquet"),
                ],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--training", type=Path, help="Directory containing the curated treino.parquet"
    )
    args = parser.parse_args()
    prepare(args.source, args.destination, args.training)
