# What's Your Language? (WYL)

Can you identify a language from just three words? WYL models that problem with a compact character-level neural network covering 50 languages. The goal is to run language identification offline on phones and low-resource hardware.

The network has **384,640 parameters**. Each checkpoint is about **1.72 MB**, including the vocabulary and validation metrics. The Python example runs on a CPU. The checkpoint size excludes the runtime and working memory. Phone latency and memory use have yet to be measured.

## Try it

Use Python 3.11 or later. Run these commands from the project root.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e .
wyl "Eu gosto disso"
```

The editable install links the command to your working copy. With the environment active, you can run `wyl` from any directory. Relative checkpoint paths are resolved from your current directory.

The default checkpoint returns the three highest softmax scores.

```text
por  Portuguese  88.43%
ita  Italian  4.41%
fra  French  1.78%
```

Enter **three or more words** separated by spaces. The CNN processes the entire cleaned sequence in one pass and returns one ranking for the text. Training still uses three-word windows. Standalone punctuation and numbers without letters do not count toward the minimum.

```sh
wyl "Eu gosto de aprender novos idiomas."
```

For languages written without spaces, segment the words first. WYL normalizes Unicode to NFC, preserves case and maps unknown characters to a shared token. It always ranks the 50 supported languages. Shared phrases and unsupported languages can produce misleading scores.

## Choose a checkpoint

By default, `wyl` loads epoch 7. Use `--checkpoint` to select a different exported file for this run. The model loads both the weights and the vocabulary from that file.

```sh
wyl "Eu gosto disso." --checkpoint checkpoints/epoch-10.pt
```

## Use from Python

```python
from wyl.model import load_checkpoint, predict

weights, vocabulary = load_checkpoint("checkpoints/epoch-07.pt")
for code, score in predict(weights, vocabulary, "Eu gosto disso")[:3]:
    print(code, vocabulary["languages"][code], score)
```

## Validation results

Epoch 7 has the highest macro F1 among the included checkpoints and is the default for inference. The validation set contains 5,311,805 distinct three-word sequences and 5,363,461 occurrences. Accuracy counts each occurrence. Macro F1 gives every language equal weight. NLL is the mean negative log likelihood in nats.

| Checkpoint | Accuracy | Macro F1 | NLL |
|---|---:|---:|---:|
| [Epoch 3](checkpoints/epoch-03.pt) | 95.68% | 89.66% | 0.1885 |
| [Epoch 4](checkpoints/epoch-04.pt) | 95.57% | 89.77% | 0.1943 |
| [Epoch 5](checkpoints/epoch-05.pt) | 95.61% | 89.84% | 0.1954 |
| [Epoch 6](checkpoints/epoch-06.pt) | 95.65% | 89.62% | 0.1865 |
| [Epoch 7](checkpoints/epoch-07.pt) | **95.72%** | **90.19%** | 0.1867 |
| [Epoch 8](checkpoints/epoch-08.pt) | 95.57% | 89.49% | 0.1895 |
| [Epoch 9](checkpoints/epoch-09.pt) | 95.59% | 89.82% | 0.1926 |
| [Epoch 10](checkpoints/epoch-10.pt) | 95.58% | 89.15% | 0.1947 |

Each file contains the weights, character IDs, ordered language codes and names, epoch, sampling exponent, and validation metrics. The confusion matrix uses true languages as rows and predictions as columns in vocabulary order. These exports omit optimizer and random generator states.

## Why a character CNN?

Three words give a model very little context, but spelling still carries useful evidence. A filter can respond to a sequence such as `ção` in Portuguese or `zione` in Italian wherever it occurs. Windows that include a space can also capture the end of one word and the start of the next. These are examples of patterns the network can learn, not hand-coded rules.

Sharing the same filters across positions keeps the parameter count small. Mean pooling captures how often a pattern activates, while max pooling keeps a strong signal even if it occurs only once. The trade-off is that global pooling loses much of the word order. An identical three-word input shared by two languages gives the network no way to know its source with certainty.

## Architecture and training

### How the CNN reads a phrase

Follow `Eu gosto disso` through [the encoder and classifier](model.py). Its 14 characters include two spaces. The three branches read the same input in parallel. For example, at the start of `gosto`, they see `go`, `gos` and `gosto` at the same position.

```mermaid
flowchart TD
    X["Eu gosto disso · 14 character IDs"] --> E["Character embeddings · 14 × 32"]
    E --> A["Conv1D + GELU<br/>2 characters · 13 × 64"]
    E --> B["Conv1D + GELU<br/>3 characters · 12 × 64"]
    E --> C["Conv1D + GELU<br/>5 characters · 10 × 64"]
    A --> P["Mean + max<br/>128 features"]
    B --> Q["Mean + max<br/>128 features"]
    C --> R["Mean + max<br/>128 features"]
    P --> M["Concatenate · 384 features"]
    Q --> M
    R --> M
    M --> Z["Linear projection + LayerNorm<br/>64 features per phrase"]
    Z --> H["Linear classifier · 50 logits"]
    H --> S["Softmax · ranked languages"]
    H -.-> F["Focal loss with language targets"]
    Z -.-> G["SIGReg across the batch"]
    F -.-> L["Training loss = focal + 0.1 × SIGReg"]
    G -.-> L
```

Solid arrows trace inference. Dotted arrows show the training objective. Each convolution produces one row per valid window and one column per filter. For example, the five-character branch has `14 − 5 + 1 = 10` windows. Pooling ignores windows that touch padding and keeps two values per filter. This gives the classifier a fixed input size even when a phrase contains more than three words.

### Why combine focal loss with SIGReg?

**Focal loss** teaches the classifier which languages fit a phrase. With γ = 2, each target language's log loss is weighted by `(1 − p)²`, where `p` is its predicted probability. This reduces the contribution of easy predictions. If a phrase occurs in two languages, both contribute in proportion to their observed counts.

**SIGReg** ([Sketched Isotropic Gaussian Regularization](https://arxiv.org/abs/2511.08544)) addresses a different question. How much of the 64-dimensional representation does the encoder use? Even after LayerNorm scales each phrase individually, many phrases could still produce nearly identical vectors. With only 64 features to capture spelling patterns across 50 languages, we want the vectors to vary across many directions.

During each training step, [the trainer](train.py) projects the batch of phrase vectors onto 32 random unit directions. For each direction, it measures how closely the projected values follow a standard normal distribution. A batch of nearly identical vectors would give a narrow spike in every direction and incur a penalty.

SIGReg adds no parameters or work at inference. It encourages diversity across the batch without using language labels. It cannot resolve identical phrases on its own. To measure its contribution to accuracy, we would need to compare otherwise identical runs with and without the penalty.

### Training settings

The training data comes from [Mozilla Common Voice Text Language Identification](https://mozilladatacollective.com/datasets/cmj8ddapc02c8mb07l6wyr882). The dataset stays local. The trainer draws samples with replacement using language counts raised to **α = 0.7**. For a sequence shared by several languages, the sampling weight is the sum of each language's contribution.

Training uses AdamW, a learning rate of 0.003, batches of 256, gradient clipping at 1.0, and a 1% character masking rate excluding spaces and padding. The archived run adopted α = 0.7 at step 276,641 during epoch 2. A fresh run uses this setting from the first step, so its results will differ.

## From Mozilla Common Voice to training data

The source is [Mozilla Common Voice Text Language Identification](https://mozilladatacollective.com/datasets/cmj8ddapc02c8mb07l6wyr882), December 2025 release. WYL uses the text field, language tag and record ID. No audio is required. Download the archive directly from Mozilla under the terms shown there. The repository contains code and metadata only for the data pipeline.

### Rebuild from the original archive

From the repository root, install the Python dependencies above. For data preparation, also install the ICU development libraries for your system, then PyICU. The reference run used PyICU 2.17 and ICU 78.3. Place one downloaded `.tar.gz` archive or its extracted `mcv_text_lid.tsv` in [data/](data/). Keep the Python files and language map in that directory.

```sh
pip install -e ".[prepare]"
python -m data.prepare
python train.py data/processed runs
```

The first run needs a new output directory. To use another path, run `python -m data.prepare /path/to/mcv_text_lid.tsv --output data-new`. Temporary files, raw data and generated files under `data/` are ignored by Git. Preparation runs on CPU and needs several GB of working space.

1. [source.py](data/source.py) streams the TSV and reads the columns by name. [languages.json](data/languages.json) fixes the training class order, Mozilla tags, segmentation methods and SHA-256 hashes for the 53 selected source packages. It preserves the original CLDR 49 ranking-based selection of 50 eligible languages, including regional variants grouped under one code. A different release may fail the hash checks.
2. [tokenization.py](data/tokenization.py) normalizes each sentence to Unicode NFC and collapses whitespace. The first eight bytes of SHA-256 over the UTF-8 bytes of `42`, a zero byte and the normalized sentence form a big-endian integer. Its remainder modulo 10 assigns buckets 0–7 to training, 8 to validation and 9 to the held-out split. Identical sentences always share a split.
3. ICU finds word boundaries in Chinese, Japanese and Thai. The remaining packages use whitespace. The tokenizer cleans surrounding punctuation, preserves case and accents, and drops terms without letters. Each group of three consecutive valid words becomes one input. For example, `Eu gosto de música.` yields `Eu gosto de` and `gosto de música`.
4. [prepare.py](data/prepare.py) counts each triple by language and split. Training takes priority when the same triple appears in multiple splits. A triple shared only by validation and held-out data is dropped from both. Counts from one split never supply targets in another. Each language must retain at least 1,000 distinct training triples and 100 in each evaluation split.
5. The pipeline writes `train.parquet`, `validation.parquet`, `heldout.parquet` and `vocabulary.json` in `data/processed/`. The trainer reads the first two splits and the vocabulary. The held-out split stays separate.

### Five worked examples

These illustrative rows use the Mozilla column names and invented record IDs. The examples show the transformation without redistributing corpus sentences. The class index is the position in the ordered language map, starting at zero.

| id | lang | sentence | Cleaned triple | Language | Class |
|---:|---|---|---|---|---:|
| 1 | pt | Eu gosto disso. | Eu gosto disso | Portuguese (`por`) | 8 |
| 2 | en | We love music. | We love music | English (`eng`) | 0 |
| 3 | es | Me gusta leer. | Me gusta leer | Spanish (`spa`) | 3 |
| 4 | fr | Il fait beau. | Il fait beau | French (`fra`) | 5 |
| 5 | de | Ich mag Musik. | Ich mag Musik | German (`deu`) | 13 |

### Character tokenization

Open [data/vocabulary.json](data/vocabulary.json) to inspect the released dictionary. Its `tokens` map contains 10,510 characters and two special tokens. Its `languages` map lists the 50 output classes in model order. Each checkpoint embeds the same dictionary. A fresh data build writes its own copy to `data/processed/vocabulary.json`.

The vocabulary is built exclusively from training triples. ID 0 is padding and ID 1 represents an unknown character. The remaining IDs follow sorted Unicode code points. Spaces are tokens too. With the released vocabulary, inspect the exact input using the same tokenizer as inference.

```sh
python -m data.tokenization "Eu gosto disso."
```

```text
Normalized Eu gosto disso
Characters ['E', 'u', ' ', 'g', 'o', 's', 't', 'o', ' ', 'd', 'i', 's', 's', 'o']
IDs [40, 88, 3, 74, 82, 86, 87, 82, 3, 71, 76, 86, 86, 82]
```

A single Portuguese occurrence has `classes = [8]` and `frequencies = [1]`. A shared triple with three Spanish and two French occurrences in the same split has `classes = [3, 5]` and `frequencies = [3, 2]`. Training turns these counts into the target distribution `[0.6, 0.4]` over those two classes.

### Reference dataset

The selected packages contain 12,404,776 source sentences.

| Split | Distinct sequences | Occurrences | Multilingual sequences |
|---|---:|---:|---:|
| Training | 49,039,208 | 69,734,616 | 53,948 |
| Validation | 5,311,805 | 5,363,461 | 406 |
| Held out | 5,310,396 | 5,360,923 | 326 |

### Convert previously prepared data (optional)

Skip this step if you used the archive pipeline above.

If you already have the original prepared directory with `vocabulario.json`, `treino.parquet` and `validacao.parquet`, convert it to a new local directory. The converter checks token IDs and language order, renames the splits and frequency column, and leaves the held-out split untouched.

```sh
python prepare.py /path/to/mozilla-50 data/processed
```

### Train with prepared data

Supply local `data/processed/train.parquet` and `data/processed/validation.parquet` files. Keep sequences disjoint across splits. Each row represents one three-word sequence with three list columns.

| Column | Contents |
|---|---|
| `ids` | Character IDs from the bundled vocabulary, including the two spaces, without padding |
| `classes` | Distinct zero-based indices in the language order of the vocabulary |
| `frequencies` | Positive occurrence counts aligned with the class indices |

```sh
python train.py data/processed runs
```

The trainer reads `vocabulary.json` from the data directory (falling back to epoch 7 for converted files), initializes fresh weights, and saves ten epoch checkpoints in a new output directory. It uses CUDA when available and otherwise runs on CPU.

### Add an archived epoch

To convert a completed training archive from the original run into the compact checkpoint format, run the exporter from the project root. It reads the epoch number from the archive and refuses to overwrite an existing file.

```sh
python export.py /path/to/archived-epoch.pt
```

## Next steps

In a seven-language validation sample, epoch 7 classified 2,535 of 10,054 Portuguese examples as Spanish (25.2%). This makes Portuguese and Spanish a useful starting point for the following work.

1. **Balance the training data.** Count distinct three-word sequences and repeated occurrences per language. Collect more varied sentences for underrepresented languages and compare the current sampling exponent (α = 0.7) with lower values that give those languages more weight.
2. **Train on confusing spellings.** Use hard negative mining to find training examples the model frequently misclassifies. Sample more of these examples alongside similar ones from the competing language, such as Portuguese `informação` and Spanish `información`. Preserve accents and include surrounding words.
3. **Handle identical phrases.** Keep probabilistic targets for phrases shared across languages, such as `de asilo político`. When the two highest scores are close, measure how often adding surrounding words resolves the ambiguity.

Compare each change against epoch 7 on the same validation set. Track recall for each language and errors in both directions for each language pair, alongside macro F1 and NLL across all 50 languages.

## License

WYL's original source code, documentation and model weights in `checkpoints/` are available under the [MIT License](LICENSE).

Third-party dependencies and metadata retain their own licenses. The [Mozilla Common Voice Text Language Identification dataset](https://mozilladatacollective.com/datasets/cmj8ddapc02c8mb07l6wyr882) is listed under CC0-1.0 and is distributed separately through Mozilla Data Collective. Follow the [platform terms](https://mozilladatacollective.com/terms/consumers) when downloading and using it.
