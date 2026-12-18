"""Shared Unicode normalization, tokenization and character IDs for WYL."""

from hashlib import sha256
from unicodedata import category, normalize

PAD, UNK = 0, 1


def normalize_text(text):
    return " ".join(normalize("NFC", text).split())


def clean(word):
    if word.isalpha():
        return word
    while word:
        if len(word) >= 2 and word[0] + word[-1] in ("‘’", "''", "’’"):
            word = word[1:-1]
        elif category(word[0])[0] == "P" and not (
            word[0] in "'’" and word[1:2].isalpha()
        ):
            word = word[1:]
        elif category(word[-1])[0] == "P" and not (
            word[-1] in "'’" and word[-2:-1].isalpha()
        ):
            word = word[:-1]
        else:
            return word.replace("’", "'") if any(map(str.isalpha, word)) else ""
    return ""


def clean_words(parts):
    return [word for word in map(clean, parts) if word]


def normalize_input(text):
    words = clean_words(normalize_text(text).split())
    if len(words) < 3:
        raise ValueError("Enter at least three valid words separated by spaces.")
    return " ".join(words)


def tokenize(text, tokens):
    return [tokens.get(ch, UNK) for ch in normalize_input(text)]


def split_id(sentence):
    digest = sha256(("42\0" + sentence).encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") % 10
    return 0 if bucket < 8 else bucket - 7


def segmenter(code, method):
    if method == "whitespace":
        return str.split
    if method != "icu":
        raise ValueError(method)
    from icu import BreakIterator, Locale, UnicodeString

    iterator = BreakIterator.createWordInstance(Locale(code))

    def words(sentence):
        # ICU reports UTF-16 offsets, so slice the UnicodeString before conversion.
        text = UnicodeString(sentence)
        iterator.setText(text)
        start = iterator.first()
        for end in iterator:
            if iterator.getRuleStatus() >= 100:
                yield str(text[start:end])
            start = end

    return words


def triples(sentence, words):
    parts = clean_words(words(sentence))
    for i in range(len(parts) - 2):
        yield " ".join(parts[i : i + 3])


def build_tokens(characters):
    return {ch: i for i, ch in enumerate(["<pad>", "<unk>", *sorted(characters)])}


def export_ids(db, pattern, split, destination, tokens):
    # A dense code point lookup implements the same fallback as tokenize().
    lookup = [UNK] * (max(ord(ch) for ch in tokens if len(ch) == 1) + 1)
    for ch, index in tokens.items():
        if len(ch) == 1:
            lookup[ord(ch)] = index
    db.execute(
        """COPY (SELECT classes,frequencies,
        list_transform(string_split(triple,''),lambda ch:coalesce($1[unicode(ch)+1],1)) AS ids
        FROM read_parquet($2) WHERE split=$3) TO $4 (FORMAT parquet, COMPRESSION zstd)""",
        [lookup, str(pattern), split, str(destination)],
    )


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    args = parser.parse_args()
    vocab = json.loads(
        Path(__file__).with_name("vocabulary.json").read_text(encoding="utf-8")
    )
    print("Normalized", normalize_input(args.text))
    print("Characters", list(normalize_input(args.text)))
    print("IDs", tokenize(args.text, vocab["tokens"]))
