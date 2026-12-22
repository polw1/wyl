"""Train a WYL architecture with temperature sampling."""

import argparse
import json
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

if __package__:
    from .data.tokenization import PAD, UNK
    from .model import DEFAULT, create, forward
else:
    from data.tokenization import PAD, UNK
    from model import DEFAULT, create, forward

ALPHA = 0.0
SEED = 17
BATCH_SIZE = 256
EPOCHS = 10


def distribution(path):
    with duckdb.connect(config={"threads": 4}) as db:
        totals = db.execute(
            """SELECT c,sum(f) FROM (SELECT unnest(classes) c,unnest(frequencies) f
             FROM read_parquet(?)) GROUP BY c ORDER BY c""",
            [str(path)],
        ).fetchall()
        assert [c for c, _ in totals] == list(range(len(totals)))
        factors = [n ** (ALPHA - 1) for _, n in totals]
        mass = sum(n**ALPHA for _, n in totals)
        cur = db.cursor().execute(
            """SELECT list_inner_product(list_select($1::DOUBLE[],list_transform(classes,lambda c:c+1)),frequencies::DOUBLE[])
               FROM read_parquet($2)""",
            [factors, str(path)],
        )
        cdf = torch.empty(
            db.execute("SELECT count(*) FROM read_parquet(?)", [str(path)]).fetchone()[
                0
            ],
            dtype=torch.double,
        )
        row = 0
        for block in iter(lambda: cur.fetchmany(262144), []):
            cdf[row : row + len(block)] = torch.tensor(
                block, dtype=torch.double
            ).flatten()
            row += len(block)
        cdf.cumsum_(0)
        assert row == len(cdf) and abs(cdf[-1].item() / mass - 1) < 1e-7
        return cdf


def sample_block(path, destination, size, seed, cdf):
    points = torch.rand(
        size, dtype=torch.double, generator=torch.Generator().manual_seed(seed)
    )
    indices = torch.searchsorted(cdf, points * cdf[-1], right=True)
    with duckdb.connect(config={"threads": 4}) as db:
        db.execute(
            """COPY (SELECT ids,classes,frequencies FROM read_parquet($1,file_row_number=true)
            JOIN (SELECT row_number() over () pos,file_row_number FROM (SELECT unnest($2::JSON::BIGINT[]) file_row_number)) USING(file_row_number)
            ORDER BY pos) TO $3 (FORMAT parquet)""",
            [str(path), json.dumps(indices.tolist()), str(destination)],
        )


def sampled_rows(path, limit, n, cdf, order, output):
    # Use a deterministic seed per block.
    size = 1048576
    with TemporaryDirectory(dir=output) as tmp:
        destination = Path(tmp) / "block.parquet"
        for pos in range(0, len(cdf), size):
            seed = order * len(cdf) + pos
            sample_block(path, destination, min(size, len(cdf) - pos), seed, cdf)
            yield from rows(destination, limit, n)
            destination.unlink()


def focal(ce):
    return (-torch.expm1(-ce)).square() * ce


def focal_loss(logits, frequencies):
    return (focal(-logits.log_softmax(1)) * frequencies).sum() / frequencies.sum()


def sigreg(z, generator):
    directions = torch.randn(z.size(1), 32, device=z.device, generator=generator)
    t = torch.linspace(0, 3, 13, device=z.device)
    normal = torch.exp(-0.5 * t.square())
    phases = (z @ F.normalize(directions, dim=0)).unsqueeze(-1) * t
    error = (phases.cos().mean(0) - normal).square() + phases.sin().mean(0).square()
    return len(z) * torch.trapezoid(error * normal, t).mean()


def rows(path, limit, n):
    with duckdb.connect(config={"threads": 2}) as db:
        cur = db.execute(
            "SELECT ids,classes,frequencies FROM read_parquet(?)", [str(path)]
        )
        while block := cur.fetchmany(8192):
            for ids, classes, frequencies in block:
                if (
                    len(ids) < 5
                    or min(ids) <= PAD
                    or max(ids) >= limit
                    or not classes
                    or len(classes) != len(frequencies)
                    or min(frequencies) <= 0
                ):
                    raise ValueError("Invalid token IDs or frequencies")
                target = [0] * n
                for label, count in zip(classes, frequencies):
                    if not 0 <= label < n or target[label]:
                        raise ValueError("Invalid or repeated language index")
                    target[label] = count
                yield torch.tensor(ids), target


def batches(stream, device):
    while batch := list(islice(stream, BATCH_SIZE)):
        sequences, targets = zip(*batch)
        yield (
            pad_sequence(sequences, batch_first=True),
            torch.tensor(targets, device=device),
        )


@torch.inference_mode()
def validate(weights, stream, n, device, space):
    weights.eval()
    confusion = torch.zeros(n, n, dtype=torch.long)
    nll = 0
    for x, y in batches(stream, device):
        logits, _ = forward(weights, x, space)
        nll -= (y * logits.log_softmax(1)).sum().item()
        confusion.index_add_(1, logits.argmax(1).cpu(), y.T.cpu())
    if (confusion.sum(1) == 0).any():
        raise ValueError("Validation must include every language")
    f1 = 2 * confusion.diag().double() / (confusion.sum(0) + confusion.sum(1))
    return {
        "nll": nll / confusion.sum().item(),
        "macro_f1": f1.mean().item(),
        "confusion": confusion.tolist(),
    }


def train(data, output, vocab, architecture="V1.2"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    noise = torch.Generator().manual_seed(SEED)
    directions = torch.Generator(device=device).manual_seed(SEED)
    limit, n = len(vocab["tokens"]), len(vocab["languages"])
    space = vocab["tokens"][" "]
    weights = create(limit, n, device, architecture=architecture)
    optimizer = torch.optim.AdamW(weights.parameters(), lr=0.003)
    output.mkdir()
    path = data / "train.parquet"
    cdf = distribution(path)
    for epoch in range(EPOCHS):
        weights.train()
        stream = sampled_rows(path, limit, n, cdf, SEED + epoch, output)
        for x, y in batches(stream, device):
            mask = (
                (torch.rand(x.shape, generator=noise) < 0.01)
                & (x != space)
                & (x != PAD)
            )
            x = x.masked_fill(mask, UNK).to(device)
            targets = y.float()
            targets /= targets.sum(1, keepdim=True)
            optimizer.zero_grad(set_to_none=True)
            logits, z = forward(weights, x, space)
            loss = focal_loss(logits, targets) + 0.1 * sigreg(z, directions)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                weights.parameters(), 1, error_if_nonfinite=True
            )
            optimizer.step()
        metrics = validate(
            weights, rows(data / "validation.parquet", limit, n), n, device, space
        )
        torch.save(
            {
                "architecture": architecture,
                "epoch": epoch + 1,
                "alpha": ALPHA,
                "weights": weights.state_dict(),
                "vocabulary": vocab,
                "validation": metrics,
            },
            output / f"epoch-{epoch + 1:02d}.pt",
        )
        print(
            f"Epoch {epoch + 1}  macro F1 {metrics['macro_f1']:.2%}  NLL {metrics['nll']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=["cnn", "v0", "v1.2"], default="v1.2")
    args = parser.parse_args()
    torch.set_num_threads(2)
    vocabulary = args.data / "vocabulary.json"
    if vocabulary.is_file():
        vocab = json.loads(vocabulary.read_text(encoding="utf-8"))
    else:
        vocab = torch.load(
            DEFAULT,
            map_location="cpu",
            weights_only=True,
        )["vocabulary"]
    train(args.data, args.output, vocab, args.model.upper())
