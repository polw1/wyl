"""Rebuild WYL's 50-language Parquet files from Mozilla Common Voice."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .source import LANGUAGES, ROOT, split_sources
from .tokenization import (
    build_tokens,
    export_ids,
    normalize_text,
    segmenter,
    split_id,
    triples,
)

SPLITS = ("train", "validation", "heldout")


def extract(job):
    path, code, label = job
    words = segmenter(code, LANGUAGES[code]["segmenter"])
    output = path.with_suffix(".csv")
    with (
        path.open(encoding="utf-8") as source,
        output.open("w", encoding="utf-8", newline="") as stream,
    ):
        write = csv.writer(stream).writerow
        for row in source:
            sentence = normalize_text(row.split("\t", 1)[1])
            split = split_id(sentence)
            for triple in triples(sentence, words):
                write((triple, split, label))
    print("Extracted", path.stem, flush=True)


def extract_all(work):
    jobs = [
        (work / f"{tag}.tsv", code, label)
        for label, (code, info) in enumerate(LANGUAGES.items())
        for tag in info["sources"]
    ]
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(extract, sorted(jobs, key=lambda job: -job[0].stat().st_size)))


def group_triples(db):
    # Keep only counts from the winning split. Shared validation/held-out rows leave both.
    db.execute("""CREATE OR REPLACE TEMP TABLE grouped AS
        WITH counts AS (
            SELECT triple, split, label, count(*)::INTEGER AS freq
            FROM input_rows GROUP BY triple,split,label
        ), marked AS (
            SELECT *,bit_or(1 << split) OVER (PARTITION BY triple) AS mask FROM counts
        )
        SELECT triple,split,list(label ORDER BY label) AS classes,
               list(freq ORDER BY label) AS frequencies
        FROM marked WHERE split=0 OR mask=(1 << split)
        GROUP BY triple,split""")


def assemble(work, output):
    output.mkdir()
    with duckdb.connect(
        config={
            "threads": 6,
            "memory_limit": "9GB",
            "temp_directory": str(work / "spill"),
        }
    ) as db:
        db.execute("SET preserve_insertion_order=false")
        db.execute(
            """COPY (SELECT *,hash(triple)%32 AS bucket
            FROM read_csv($1,columns={'triple':'VARCHAR','split':'INTEGER','label':'UTINYINT'},
            header=false,auto_detect=false,delim=',',quote='"',escape='"'))
            TO $2 (FORMAT parquet, PARTITION_BY(bucket))""",
            [str(work / "*.csv"), str(work / "parts")],
        )
        characters = set()
        sizes = [[0, 0, 0] for _ in LANGUAGES]
        for bucket in sorted((work / "parts").glob("bucket=*")):
            db.read_parquet(str(bucket / "*.parquet")).create_view(
                "input_rows", replace=True
            )
            group_triples(db)
            for split, label, count in db.sql("""SELECT split,label,count(*) FROM
                (SELECT split,unnest(classes) AS label FROM grouped) GROUP BY split,label""").fetchall():
                sizes[label][split] += count
            cur = db.execute("SELECT triple FROM grouped WHERE split=0")
            while batch := cur.fetchmany(65536):
                characters.update("".join(t for (t,) in batch))
            db.execute(
                "COPY (SELECT * FROM grouped ORDER BY hash(triple,42)) TO ? (FORMAT parquet)",
                [str(work / f"{bucket.name}.parquet")],
            )
            print("Grouped", bucket.name, flush=True)
        for code, counts in zip(LANGUAGES, sizes):
            if any(n < minimum for n, minimum in zip(counts, (1000, 100, 100))):
                raise ValueError(f"Insufficient coverage for {code}: {counts}")
        tokens = build_tokens(characters)
        vocab = {
            "tokens": tokens,
            "languages": {c: info["name"] for c, info in LANGUAGES.items()},
        }
        (output / "vocabulary.json").write_text(
            json.dumps(vocab, ensure_ascii=False), encoding="utf-8"
        )
        for split, name in enumerate(SPLITS):
            export_ids(
                db, work / "bucket=*.parquet", split, output / f"{name}.parquet", tokens
            )
            print("Encoded", name, flush=True)


def prepare(source, destination):
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    with TemporaryDirectory(dir=destination.parent) as folder:
        work = Path(folder)
        split_sources(source, work)
        extract_all(work)
        assemble(work, work / "output")
        (work / "output").rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "processed")
    args = parser.parse_args()
    if args.source is None:
        sources = [*ROOT.glob("*.tar.gz"), *ROOT.glob("mcv_text_lid.tsv")]
        if len(sources) != 1:
            parser.error(
                "Place one Mozilla .tar.gz or mcv_text_lid.tsv in data/ or pass its path."
            )
        args.source = sources[0]
    prepare(args.source, args.output)
