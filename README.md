# What's Your Language? (WYL)

WYL identifies **50 languages from three or more words**. It runs offline on CPU. The default [V1.2 checkpoint](checkpoints/v1.2.pt) contains 424,704 parameters and its vocabulary in **1.87 MB**. The design targets phones and low-end hardware. Device memory and latency still need measurement.

## Try it

From the repository root with Python 3.11 or newer, run

```sh
pip install -e .
wyl "Eu gosto de aprender novos idiomas."
wyl "can we know" --model v1.2
wyl "can we know" --model v0
wyl "can we know" --model cnn
wyl "Eu gosto disso" --checkpoint checkpoints/epoch-07.pt
```

| Model | Input and network | Bundled weights | Top prediction for “can we know” |
|---|---|---|---|
| `cnn` | Character CNN | [Epoch 10](checkpoints/epoch-10.pt) | English 65.64% |
| `v0` | Character CNN + Transformer | [V0](checkpoints/v0.pt) | Nigerian Pidgin 54.73% |
| `v1.2` (default) | Character n-grams + CNN + Transformer | [Lowest pilot NLL, step 766,240](checkpoints/v1.2.pt) | English 99.99% |

These are softmax scores for one example. Shared phrases and unsupported languages can receive high scores. Separate words with spaces before inference.

```python
from wyl.model import CHECKPOINTS, load_checkpoint, predict

for name, path in CHECKPOINTS.items():
    weights, vocabulary = load_checkpoint(path)
    print(name, predict(weights, vocabulary, "I dey go")[:3])
```

## How V1.2 works

[Tokenization](data/tokenization.py) normalizes Unicode and maps characters to IDs. [N-grams](model/ngrams.py) describe each position using one to four characters ending there. For example, the last position in `casa` uses `a`, `sa`, `asa` and `casa`. Each order uses eight dimensions of the same embedding table. Spaces and unknown characters break the sequence.

```mermaid
flowchart TD
    A[Three words] --> B[Character n-grams · 4 × 8 dimensions]
    B --> C[Shared CNN on the phrase]
    B --> D[Shared CNN on each word]
    C --> E[64 phrase features]
    D --> F[Three word vectors + positions]
    F --> G[Two-head Transformer + mean pooling]
    E --> H[Linear classifier]
    E --> I[Concatenate phrase and context]
    G --> I
    I --> J[Linear correction]
    H --> K[Add logits]
    J --> K
    K --> L[Average windows, then softmax]
```

The [CNN](model/cnn.py) detects local spelling patterns with filters of widths 2, 3 and 5. The [Transformer](model/transformer.py) uses word order and context to adjust the language scores. Both hybrid models average logits across overlapping three-word windows. The original CNN reads the entire phrase in one pass. The [functional API](model/__init__.py) passes weights explicitly and selects the encoder from checkpoint metadata.

## V1.2 evaluation

| Split | Triple occurrences | Accuracy | NLL |
|---|---:|---:|---:|
| Full revised validation | 8,618,920 | 98.77% | 0.04334 |
| FLORES-200 dev | 1,094,029 | 93.49% | 0.58424 |

Internal recall reached 95% on both seen and unseen triples for 44 of 50 languages. On FLORES-200 dev, 35 of 48 mapped languages reached 95% after grouping varieties. This external evaluation excludes Nigerian Pidgin and Saraiki. Training data and architecture changed together across releases.

See [data and training](data/README.md) for sources, the standalone training recipe and its limits. [MIT](LICENSE) covers WYL code and documentation. Third-party material retains its own terms. Training corpora are distributed separately.
