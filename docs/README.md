# Documentation

This directory holds the user guides, model card, architecture notes and evaluation records for Wind-Up Language Recognition. Start with the document that matches your task.

## Start here

| Document | What it covers |
| --- | --- |
| [Getting started](getting-started.md) | Install, Python API, ticket fields, uncertainty, errors and performance |
| [Model card](model-card.md) | Bundled v23 model: intended use, architecture, provenance, evaluation and limits |
| [Architecture](architecture.md) | Feature pipeline, numpy runtime, checkpoint formats and the optional ticket guard |
| [Ticket guard](ticket-guard.md) | Opt-in sentence-level veto for support tickets |
| [Training](training.md) | Public-data preparation, training and checkpoint selection |
| [FLORES benchmark](flores-benchmark.md) | How the public FLORES-200 evaluation is produced |
| [Experiments](experiments.md) | Experimental checkpoints, selection rules and recorded results |
| [Label-noise audit](label-noise-audit.md) | Teacher-based check of stored training labels (research E0.1) |
| [Datasets](datasets.md) | Which sources may be trained on, which are evaluation-only, and how they are fetched |
| [English and Spanish status](en-es-status.md) | Priority languages: measurements, causes, tried options and open decisions |
| [Why v23 answers und](und-diagnosis.md) | Refusal reasons of the v23 acceptance policy on FLORES and CommonLID (kanban U1) |
| [Acceptance experiments](acceptance-experiments.md) | Every attempt to refuse less without losing precision, with the measured cost of each |
| [Evaluation validity](evaluation-validity.md) | Seeds, test-set reuse, short-text proxies, label definitions and the reporting checklist |
| [GlotLID comparison](glotlid-comparison.md) | v23 against GlotLID v4 on the same 100-code FLORES items, with the seed caveat |
| [188-language roadmap](roadmap-200-languages.md) | Scope, data, evaluation and milestones for the 188-language model |
| [M0 language inventory](m0-language-inventory.md) | Which FLORES languages have training data, and why the target is 188 |
| [PyTorch tutorial](pytorch-tutorial.md) | Tensors, gradients and a small training exercise |
| [v21 benchmark](benchmark.md) | Historical v21 diagnostics for the previous release |

## Records and policies

- `evaluation.json`: original public-base measurements for the original base hash; do not attribute them to a later release (see [benchmark](benchmark.md)).
- `evaluation-v20.json`, `evaluation-v21.json`: machine-readable summaries for the v20 and v21 checkpoints.
- `evaluation-acceptance-2026-12-14.json`: the acceptance-rule experiments above, for scripts.
- v23 has no separate machine-readable JSON; results are in [model card](model-card.md) and [experiments](experiments.md).
- [CHANGELOG.md](../CHANGELOG.md): release notes and version history.
- [CONTRIBUTING.md](../CONTRIBUTING.md): development setup, pull-request guidance and licensing.
- [SECURITY.md](../SECURITY.md): security reporting and deployment cautions.
- [MODEL_LICENSE.md](../MODEL_LICENSE.md): terms for the released weights.
- [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md): upstream data and attribution.

## Reading a result

Numbers in this repository come from reporting-only data unless a document says otherwise. Public benchmarks do not establish accuracy for your application; evaluate accepted accuracy together with coverage on your own held-out texts.

- Raw accuracy counts every input, including `und` as wrong.
- Coverage is the share of inputs the acceptance policy accepts.
- Accepted precision is the share of accepted answers that are correct.
- An `und` result is a deliberately withheld answer, not a language label.
