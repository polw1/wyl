# What's Your Language? (WYL)

WYL identifies **50 languages from as few as three words**. The V0 release runs offline on CPU and targets low-end devices. Its 424,704 parameters and character vocabulary fit in a **1.87 MB checkpoint**. Runtime memory usage and inference latency remain unmeasured.

## Try it

Use Python 3.11 or newer. From the repository root, run

```sh
pip install -e .
wyl "Eu gosto disso"
wyl "Eu gosto de aprender novos idiomas."
```

The first example ranks Portuguese first (99.96%). Scores are softmax estimates. Shared phrases and unsupported languages can be misleading. For languages without spaces, separate the words first.

```python
from wyl.model import load_checkpoint, predict

weights, vocabulary = load_checkpoint()
print(predict(weights, vocabulary, "We love music")[:3])
```

The default is [V0](checkpoints/v0.pt). Use `wyl "Eu gosto disso" --checkpoint checkpoints/epoch-07.pt` to run the previous release.

## What changed

The CNN recognizes spelling patterns such as Portuguese `ção`. Pooling summarizes those patterns across a phrase but loses much of their order. V0 also encodes each word with the same CNN. A two-head Transformer uses word positions and context to adjust the CNN's 50 language scores.

```mermaid
flowchart TD
    A[Three words] --> B[Character CNN over the phrase]
    A --> C[Same CNN on each word]
    B --> D[64 phrase features]
    C --> E[3 word vectors + positions]
    E --> F[Transformer encoder + mean pooling]
    D --> G[Linear classifier]
    D --> H[Concatenate phrase and context]
    F --> H
    H --> I[Linear correction]
    G --> J[Add scores]
    I --> J
    J --> K[Softmax over 50 languages]
```

For longer text, WYL averages the scores of overlapping three-word windows **before** softmax. For example, four words produce two windows.

## Validation

On the same 5,363,461 validation occurrences of triples absent from training, accuracy rose from **95.72% to 97.25%** (+1.53 percentage points). Both the training data and architecture changed.

| V0 evaluation | Accuracy |
|---|---:|
| Previously unseen triples | 97.25% |
| Previously seen triples | 98.12% |
| Combined, 8,619,994 occurrences | **97.58%** |

The selected checkpoint (step 574,680) reached 95% recall in both groups for 45 of 50 languages. Spanish, Portuguese, Indonesian, Italian and Nigerian Pidgin fell short in at least one group.

## Data and training

V0 expanded Mozilla Common Voice with books and news, then removed reviewed English passages from other language labels. Training grew from 49.04 to 53.11 million distinct triples. [Data preparation](data/README.md) covers sources, filtering, tokenization and local training.

## License

[MIT](LICENSE) covers WYL code and documentation. Third-party material retains its own terms. Training corpora are distributed separately.
