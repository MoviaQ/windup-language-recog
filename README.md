<p align="center"><img src="assets/logo.png" alt="Wind-Up: a winding key and language-inspired mark" width="240"></p>

<h1 align="center">Wind-Up Language Recognition</h1>
<p align="center">A small numpy model. One text in, one language code out.</p>
<p align="center">
  <a href="https://github.com/MoviaQ/windup-language-recog/actions/workflows/ci.yml"><img alt="CI: tests" src="https://github.com/MoviaQ/windup-language-recog/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Software license: MIT" src="https://img.shields.io/badge/software-MIT-blue">
  <img alt="100 languages" src="https://img.shields.io/badge/languages-100-green">
  <img alt="Offline inference" src="https://img.shields.io/badge/inference-offline-orange">
  <img alt="Python 3.10 or newer" src="https://img.shields.io/badge/Python-3.10%2B-blue">
</p>

Wind-Up recognizes the language of short messages and longer text using hashed character fragments, whole words, and a compact neural network. Load the included weights once and run inference locally on your CPU. No API key or remote inference service is required.

The bundled v23 model (`model.npz`, 8.3 MB) is one network trained on a ~15M-row (14,922,863) multidomain corpus plus isolated-word rows, with a validation-fitted acceptance policy. Inference needs only numpy and ftfy. See the [model card](docs/model-card.md) for provenance, results and limits.

On FLORES-200 devtest (100 codes), raw accuracy is 99.33% on full sentences and 93.30% on texts of 20 characters or fewer. Against v22 on the same items, the paired difference is +2.06 pp at 20 characters or fewer; the full-sentence +0.07 pp also appears in a control retrained without the augmentation, so it reflects the corpus rebuild, not E1.0; against Meta's NLLB lid218e, v22 was +0.14 pp and +1.86 pp, and v23 adds its measured gain on top. These are public-benchmark results, not a guarantee for your data.

Training uses PyTorch, so the code also works as a practical introduction to it.

## Why Wind-Up

- **Offline and private.** Inference runs on the local CPU with numpy and ftfy. There is no API key, no remote inference service, and input text stays in the calling process.
- **Small footprint.** The int8 checkpoint is 8.3 MB; the same architecture measured about 56 MB of RSS and a median of about 0.19 ms per text on one CPU thread for v23.
- **Strong on short text.** Raw accuracy is 93.30% at 20 characters or fewer on FLORES-200 devtest (v22: 91.24%), with no loss on longer texts.
- **100 languages, one model.** Coverage spans large languages and wider geographic reach; codes are listed in [data/languages.json](data/languages.json) and are a coverage choice, not a popularity ranking.
- **Honest uncertainty.** A fitted acceptance policy can withhold a prediction as `und`; the API also exposes confidence and margin. The optional [ticket guard](docs/ticket-guard.md) adds a sentence-level veto for support tickets.
- **Practical API surface.** Single-text, batch, ticket-field, confidence-detail and guarded-ticket inference, plus a small CLI.
- **Reproducible and documented.** The [model card](docs/model-card.md), [experiments](docs/experiments.md), [training guide](docs/training.md) and tests record data provenance, split separation, selection rules and measured results.
- **Clear licensing.** Software, authored examples and the logo are MIT; the released weights are CC BY-SA 4.0 with upstream attribution in [third-party notices](THIRD_PARTY_NOTICES.md).

## At a glance

| | |
|---|---|
| Model | Wind-Up Language Recognition v23 (2026-12-04) |
| Checkpoint | `model.npz`, 8.3 MB, row-wise int8 embedding |
| Languages | 100 language codes |
| Runtime | Python 3.10+, numpy + ftfy; no PyTorch |
| Measured footprint | about 56 MB RSS; about 0.19 ms median per text (v23) |
| FLORES-200 devtest | 99.33% raw accuracy (full), 93.30% (≤20 characters) |
| Code / weights | MIT / CC BY-SA 4.0 |

## Quick start

```bash
git clone https://github.com/MoviaQ/windup-language-recog.git
cd windup-language-recog
./setup.sh
.venv/bin/python language_detector.py predict "Nie mogę zalogować się do konta."
```

`setup.sh` creates a virtual environment and installs numpy and ftfy (about 90 MB). Python 3.10+ and an internet connection are needed for installation; inference then runs offline. The bundled `model.npz` needs no training before use. PyTorch is only needed to train (`requirements-training.txt`) or to read old `.pt` checkpoints.

## Python API

Run from the repository directory, or add it to your Python import path:

```python
from language_detector import LanguageDetector

detector = LanguageDetector("model.npz")
print(detector.predict("Nie mogę zalogować się do konta."))
print(
    detector.predict_many(
        [
            "I cannot sign in to my account.",
            "Ich kann mich nicht anmelden.",
        ]
    )
)
print(
    detector.predict_ticket(
        title="Login problem",
        description="Nie mogę się zalogować po zmianie hasła.",
    )
)
print(detector.predict_details("Non riesco ad accedere al mio account."))
```

The model returns short language codes, such as `pl`, `en`, `de`, `it`, and `ja` for Japanese. All 100 supported codes are listed in [data/languages.json](data/languages.json); the list is a coverage choice, not a ranking of the world's most popular languages.

`predict` chooses one supported language (raising `NoLettersError` on letterless text). `predict_many` preserves input length (`len(output) == len(input)`) and returns `"und"` for letterless items instead of aborting the batch. `predict_ticket` cleans a title and description, preferring substantive description text. `predict_details` adds confidence, margin, calibration status, `und_reason`, `reasons`, and optional `top_k` / `allowed_languages` filtering. `predict_guarded_ticket(title, description)` is an opt-in variant for support tickets: it can return `und` when one sentence confidently disagrees with the whole-ticket vote. See [ticket guard](docs/ticket-guard.md) for behavior, limits, and the small directional evaluation. The v23 policy applies a fitted temperature, a global confidence cutoff and a per-length top-2 margin floor, plus per-language cutoffs and margin floors for 50 languages, added on 2026-12-14 so that obvious text is answered instead of refused. An explicitly calibrated model can return `und` when its stored acceptance policy rejects an input; `predict_ticket(..., allow_uncertain=True)` requires such a checkpoint. Confidence is not a guarantee of correctness, and uncertainty mode is not an out-of-distribution detector.

## How it works

```text
Text → local cleanup → hashed character n-grams + words
     → mean embedding → MLP → logits → language code
     → optional language/length confidence cutoffs → language code or und
```

The release uses 131,072 hash buckets, 64-dimensional embeddings stored as int8, character n-grams of lengths 1–5, and weighted whole-word features. No vocabulary download or transformer runtime is needed. In the v23 measurement a process using the model needed about 56 MB of RAM, and median latency was 0.19 ms per text on one CPU thread (p95 0.58 ms); the model card records the measurement conditions. See [architecture](docs/architecture.md) for the design and [the PyTorch tutorial](docs/pytorch-tutorial.md) for tensors, gradients, and a small training exercise.

## Quality and limitations

Short text can be ambiguous: shared words, names, code snippets, mixed languages, and closely related languages may not contain enough evidence for a reliable label. The model predicts one language per input and does not identify language spans. Performance on public corpora does not establish accuracy for your application.

Known weak spots: Bosnian and Croatian are usually withheld (`und`), English and Malay/Indonesian are withheld more often than other languages, and Norwegian Nynorsk (not a label) is answered as Bokmål (`nb`). The [model card](docs/model-card.md) explains provenance and evaluation limits, and [experiments](docs/experiments.md) records how the model was built and compared; latency depends on hardware and text length.

## Documentation

- [Documentation index](docs/README.md) — reading order and record map
- [Getting started and API behavior](docs/getting-started.md)
- [Model card](docs/model-card.md)
- [Architecture and preprocessing](docs/architecture.md)
- [Ticket guard (optional support-ticket veto)](docs/ticket-guard.md)
- [FLORES-200 benchmark method](docs/flores-benchmark.md)
- [Experiments and selection records](docs/experiments.md)
- [Datasets and licences](docs/datasets.md)
- [Reproduce public-data training](docs/training.md)
- [Learn PyTorch with this model](docs/pytorch-tutorial.md)
- [Historical v21 diagnostics](docs/benchmark.md)
- [Contributing](CONTRIBUTING.md) and [security reporting](SECURITY.md)

## Working with AI coding agents

Open the repository in Codex or another coding agent. [AGENTS.md](AGENTS.md) provides verified commands, file ownership context, and architecture notes so changes start from the actual implementation.

## Licenses

Software, project-authored demo and synthetic examples, and the logo are licensed under [MIT](LICENSE). The released model weight contributions are offered under [CC BY-SA 4.0](MODEL_LICENSE.md), with upstream rights and attribution described in [third-party notices](THIRD_PARTY_NOTICES.md). Source datasets are not distributed or relicensed by this repository.
