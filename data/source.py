"""Read the selected Common Voice packages without unpacking arbitrary archive paths."""

import codecs
import csv
import json
import tarfile
from contextlib import ExitStack
from hashlib import file_digest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LANGUAGES = json.loads((ROOT / "languages.json").read_text(encoding="utf-8"))


def read_tsv(stream):
    reader = csv.reader(codecs.iterdecode(stream, "utf-8-sig"), delimiter="\t")
    header = next(reader, [])
    key, lang, text = map(header.index, ("id", "lang", "sentence"))
    for row in reader:
        if len(row) != len(header) or not row[key].isascii() or not row[key].isdigit():
            raise ValueError(f"Invalid record at line {reader.line_num}")
        sentence = " ".join(row[text].split())
        if sentence:
            yield row[lang].strip(), int(row[key]), sentence


def sentences(source):
    if source.suffix == ".tsv":
        with source.open("rb") as stream:
            yield from read_tsv(stream)
        return
    found = False
    with tarfile.open(source, "r|gz") as archive:
        for member in archive:
            if member.isfile() and Path(member.name).name == "mcv_text_lid.tsv":
                if found:
                    raise ValueError("Duplicate mcv_text_lid.tsv")
                found = True
                with archive.extractfile(member) as stream:
                    yield from read_tsv(stream)
    if not found:
        raise ValueError("Missing mcv_text_lid.tsv")


def split_sources(source, work):
    hashes = {
        tag: h for info in LANGUAGES.values() for tag, h in info["sources"].items()
    }
    with ExitStack() as stack:
        files = {
            tag: stack.enter_context(
                (work / f"{tag}.tsv").open("x", encoding="utf-8", newline="")
            )
            for tag in hashes
        }
        for tag, key, text in sentences(source):
            if tag in files:
                files[tag].write(f"{key}\t{text}\n")
    for tag, expected in hashes.items():
        with (work / f"{tag}.tsv").open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(
                    f"Source mismatch for {tag}. Use the documented Mozilla release."
                )
