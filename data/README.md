# Data preparation for V0

## Sources and changes

We started with 12,404,776 sentences from the December 2025 [Mozilla Common Voice Text Language Identification release](https://mozilladatacollective.com/datasets/cmj8ddapc02c8mb07l6wyr882) (CC0). Follow [Mozilla's terms](https://mozilladatacollective.com/terms/consumers) when obtaining the archive. The [language map](languages.json) links 53 source packages to 50 labels.

| Stage | Distinct training triples |
|---|---:|
| Common Voice | 49,039,208 |
| First books and news | 49,666,154 |
| Second collection and Indonesian review | 49,832,467 |
| Broader coverage in five languages | 53,109,308 |
| V0 after the final review | 53,108,562 |

Books came from Project Gutenberg, Internet Archive, Umsida Press, CIFOR-ICRAF and Zenodo. News sources included Rijksoverheid, VOA Indonesia and Wikinews. The last expansion focused on Portuguese, Indonesian, English, Spanish and Italian. Portuguese reached 1,724,663 distinct triples and Indonesian reached 1,021,104. Source licenses vary by work. The additional collections and their review records are not bundled.

The second review removed 241 English occurrences labeled Indonesian. In the final review, relative word frequencies flagged likely English passages for inspection in context. We subtracted 1,387 confirmed occurrences from Spanish (934), Italian (421), Portuguese (16) and Indonesian (16). We kept mixed-language boundaries, valid uses of shared words and other labels for the same text. V0 kept the original validation files unchanged.

## From sentences to IDs

Normalize Unicode to NFC, collapse whitespace and assign whole sentences to training, validation and held-out partitions by a seeded hash (80/10/10). Segment by whitespace or ICU, clean punctuation, preserve case and accents, and slide a three-word window by one word. Group identical triples and retain frequencies within each partition. Three Spanish and two French observations give a target of 60% Spanish and 40% French.

The original pipeline gives training priority when triples overlap. The separate seen validation group counts only validation occurrences of triples that also appeared in training. Its language labels may differ from those in training.

These illustrative rows use the Mozilla column names and invented record IDs. The examples show the transformation without redistributing corpus sentences. The class index is the position in the ordered language map, starting at zero.

| id | lang | sentence | Cleaned triple | Language | Class |
|---:|---|---|---|---|---:|
| 1 | pt | Eu gosto disso. | Eu gosto disso | Portuguese (`por`) | 8 |
| 2 | en | We love music. | We love music | English (`eng`) | 0 |
| 3 | es | Me gusta leer. | Me gusta leer | Spanish (`spa`) | 3 |
| 4 | fr | Il fait beau. | Il fait beau | French (`fra`) | 5 |
| 5 | de | Ich mag Musik. | Ich mag Musik | German (`deu`) | 13 |

[Tokenization](tokenization.py) maps each character, including spaces, to an ID in the [vocabulary](vocabulary.json). ID 0 pads batches and ID 1 represents unseen characters. The model uses 32-dimensional embeddings and 64 filters each of widths 2, 3 and 5. Each word receives two space characters on both sides so even one-letter words support the widest filter.

## Run locally

Install ICU development libraries and place the Mozilla archive or extracted `mcv_text_lid.tsv` in `data/`. From the repository root, use fresh output directories.

```sh
pip install -e ".[prepare]"
python -m data.prepare
python -m data.tokenization "Eu gosto disso."
python train.py data/processed runs
```

This rebuilds the Mozilla portion. For previously prepared data, use `python prepare.py /path/to/mozilla-50 data/processed --training /path/to/curadoria-04` instead of the preparation command. The first directory supplies vocabulary and validation. The optional second directory supplies the expanded training Parquet with the same character and class IDs.

The standalone trainer fits the V0 architecture with focal loss and SIGReg. It uses balanced sampling (α = 0), batches of 256 and AdamW. This is a local training recipe. It does not reproduce the published weights or checkpoint selection. Validation in this script covers unseen triples only.
