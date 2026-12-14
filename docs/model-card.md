# Model card — Wind-Up Language Recognition v23

## Model details

| | |
| --- | --- |
| Model | Wind-Up Language Recognition, model v23 |
| Release | 2026-12-04 |
| Checkpoint | `model.npz` (8.3 MB, row-wise int8 embedding) |
| Checkpoint SHA-256 | `72ddac8df3bf4fe7f46b9e96f2ec60f74274525f0d1941ce1d7f26f51273d423` |
| Languages | 100 codes ([data/languages.json](../data/languages.json)) |
| Parameters | about 8.4 million (99.7% in the embedding table) |
| Training rows | 14,922,863 sentences, plus 14,302,857 isolated-word rows |
| Runtime | Python 3.10+, numpy + ftfy; no PyTorch |
| Software license | MIT ([LICENSE](../LICENSE)) |
| Weight license | CC BY-SA 4.0 ([MODEL_LICENSE.md](../MODEL_LICENSE.md)) |

## Quick use

```python
from language_detector import LanguageDetector

detector = LanguageDetector("model.npz")
print(detector.predict("Nie mogę zalogować się do konta."))
print(detector.predict_details("Non riesco ad accedere al mio account."))
```

See [getting started](getting-started.md) for installation, batching, ticket APIs and uncertainty modes.

## Intended use

A local CPU classifier for application messages and general text, with exploratory language routing. It covers 100 language codes, including `ja` for Japanese, and predicts one language per input (no spans, no translation).

- `predict` and `predict_many` always choose a supported code.
- `predict_details` and `predict_ticket(..., allow_uncertain=True)` can abstain with `und`.
- The optional `predict_guarded_ticket(title, description)` adds one sentence-level veto for support tickets and can also abstain; see [ticket guard](ticket-guard.md).

## Architecture and inference

The network is one mean EmbeddingBag: 131,072 buckets, 64 dimensions, character n-grams 1–5, and whole-word hashes repeated four times. It is followed by a 128-unit ReLU hidden layer and 100 logits. Cleanup uses ftfy and local regexes and keeps at most 2,000 cleaned characters.

Training adds one isolated word for each training sentence that has one (research E1.0, [experiments](experiments.md) Exp F). That changes the training distribution only: the inference model and feature pipeline are identical to v22.

- **Storage.** `model.npz` is 8.3 MB. The embedding table is row-wise int8 (one float32 scale per row); the small layers are float32. The int8 table stays int8 in memory, and only the rows a text uses are converted.
- **Runtime.** Inference uses numpy only (`numpy_runtime.py`); PyTorch is not needed.
- **Measured for v23** (single process, single thread, 2,000 FLORES texts, cache cleared before every call, idle machine):
  - model load: 0.031 s;
  - median `predict`: 0.19 ms; p95: 0.58 ms.

  The v22 card reported 0.43 ms under a busier machine; architecture and feature pipeline are unchanged, so read the difference as measurement conditions, not speed-up.

**Acceptance.** A text is accepted when its temperature-scaled softmax top-1 probability reaches the cutoff for the predicted language and the text's length group. Length groups come from `evidence_profile`: more than three words, or at least eight CJK/kana/Hangul characters, counts as long. Otherwise the per-language cutoff applies, then the global one.

- v23 uses a global confidence cutoff plus a per-length top-2 margin floor, selected by two-fold cross-fitting. Unlike Exp E/v22, the margin component helped here.
- **Per-language override (2026-12-14).** English was refused about half the time, and most of those refusals had the right raw answer, because the margin floor is a single global value ([refusal diagnosis](und-diagnosis.md)). English now stores its own cutoff (0.50) and margin floor (0.30), fitted on the FLORES dev validation split; every other language keeps the v23 global policy. This trades a small number of false positives for coverage on obvious English. No other language is affected, because the override is keyed by the predicted language.
- There is no ensemble agreement gate and no single-word table: cross-fitting showed no gain from them.
- A high score is not a guarantee of correctness, and abstention is not an out-of-distribution detector.

## Provenance and model selection

**Training data.** 14,922,863 rows, at most 150,000 per language, from the multidomain corpus (`prepare_multidomain_data.py --cap 150000`; sources in [third-party notices](../THIRD_PARTY_NOTICES.md)). This is a rebuild of the v22 corpus; it has three rows more than the Exp D build.

- Domain mix: web 40%, Wikipedia 30%, short sentences 15%, other 15%. 30% of rows are short crops.
- Three labels have fewer rows: bo 107,756, gn 123,237, tn 141,867.
- Removed from the corpus: every FLORES-200 dev and devtest sentence (exact match or at least 50% shingle overlap); the public WiLI/MASSIVE evaluation splits; the project's authored test sets.

**Augmentation.** 14,302,857 isolated-word rows (`--word-row-share 1.0`): one randomly chosen word, at least three characters, from each training sentence that has one. A word must survive `ticket_v2`, so mojibake that ftfy turns into symbols never becomes a row. Validation is never augmented.

**Training and selection.** Adam, learning rate 0.003, batch 512, dropout 0.05. Six epochs maximum with patience 2; epoch 5 was selected by macro F1 on FLORES dev. No test data selected anything.

**Acceptance policy.** Fitted by `tools/fit_acceptance.py` on the int8 network, using:

- FLORES dev;
- in-corpus validation (`prepared_v3/valid.csv`);
- public validation (`valid_short.csv`);
- one half of the Nynorsk negatives (`nn` is not a label).

Thresholds maximise correct − 25 × wrong among accepted texts. Fitting texts that also occur in reporting data were dropped (2,429 rows, recorded). Owner decision: Bokmål answers are kept, so Nynorsk is not penalised during fitting (negative scale 0). Temperature 0.9436; cross-fitting selected global + margin.

Provenance (data hashes, counts, the cross-fit table, the tool's git commit) is stored in the release file's `source_metadata.acceptance_fit`.

## Evaluation (reporting-only data)

**FLORES-200 devtest** (100 codes; prefixes are word-truncated at 20/50/100 characters):

| Slice | Raw accuracy, v23 | Raw accuracy, v22 | Coverage, v23 | Accepted precision, v23 | Accepted errors, v23 (v22) |
|---|---|---|---|---|---|
| full | **99.33%** | 99.27% | 96.70% | 99.99% | 5 (5) |
| ≤20 chars | **93.30%** | 91.24% | **81.64%** | 99.66% | **280** (388) |
| 21–50 | 98.57% | 98.32% | 93.87% | 99.95% | **49** (56) |
| 51–100 | 99.22% | 99.14% | 96.29% | 99.99% | 11 (8) |
| >100 | 99.44% | 99.37% | 96.93% | 100.00% | 2 (3) |

Paired against v22 on the same items (bootstrap over sentences, McNemar):

| Slice | Difference | 95% CI | p |
|---|---|---|---|
| full | +0.07 pp | +0.02..+0.11 | 0.0024 |
| ≤20 | +2.06 pp | +1.92..+2.21 | 2.5e-169 |
| 21–50 | +0.25 pp | +0.18..+0.31 | 6.5e-13 |
| 51–100 | +0.08 pp | +0.03..+0.12 | 0.0013 |
| >100 | +0.07 pp | +0.03..+0.11 | 0.0041 |

**Attribution.** The +0.07 pp full-sentence difference over v22 also appears when the same recipe is retrained without word rows on the rebuilt corpus: control vs v22 is +0.07 pp, and v23 vs control is −0.01 pp (p=0.72). The short-text gain is the part attributable to E1.0: v23 is +2.28 pp over the control at ≤20 characters (p=3e-206), while the control is −0.22 pp below v22 there. Read the full-sentence row as release-to-release, not as an effect of the augmentation.

Against NLLB lid218e (restricted to these 100 codes), the v22 comparison is +0.14 pp on full sentences and +1.86 pp at ≤20 characters; v23 adds its measured gain over v22 on top.

**Public test** (189,599 WiLI/MASSIVE texts):

| | v23 | v22 |
|---|---|---|
| Raw accuracy | **98.24%** | 98.00% |
| Coverage | 93.06% | 93.10% |
| Accepted precision | **99.776%** | 99.768% |
| Accepted errors | **395** | 409 |
| ≤3 words: raw / coverage / errors | **95.86% / 81.18% / 17** | 94.05% / 74.45% / 27 |

With the 2026-12-14 English override the same test reads: coverage 93.99%, accepted precision 99.574%, 760 accepted errors (+1,401 correct accepted against 365 extra errors, most of them mislabelled English text). Raw accuracy is unchanged because the weights are unchanged. The v23 column above is the release as it shipped; both are reported so the trade stays visible.

**CommonLID web benchmark** (evaluation-only data, raw top-1, no acceptance policy; see Exp J in [experiments](experiments.md)):

| Slice | Lines | v23 |
|---|---:|---:|
| Raw accuracy | 350,463 | **95.65%** |
| Macro accuracy over covered labels | 57 | 93.27% |
| Macro F1 over covered labels | 57 | 85.01% |
| Coverage with the release policy | 350,463 | 86.39% |
| Accepted precision (accepted errors) | 302,675 | 99.64% (1,084) |
| English | 27,230 | 84.3% |

These are raw top-1 accuracy on the 57 labels the model covers, not the macro-F1 the CommonLID paper reports for full-coverage systems (GlotLID 60.4 macro-F1 over all 109 varieties, 68.6 on covered ones); the subsets and the statistic differ. Lines whose gold tag is outside the 100-code label set (22,354) are excluded and counted. Exact overlap with the training corpus is 0.49% (1,765 lines).

**Nynorsk** (not a label). Accepted means answered as some label:

| Set | v23 accepted | v22 accepted |
|---|---|---|
| Reporting half of `nn.csv` (10,015) | 73.3% (7,242 as nb) | 68.2% (6,691 as nb) |
| FLORES devtest `nno_Latn` (3,777) | 74.8% (2,798 as nb) | 70.9% (2,650 as nb) |

**Authored tickets** (84, AI-authored and not human-verified). C = correct, E = accepted wrong, U = withheld:

| API | v23 | v22 |
|---|---|---|
| whole-ticket `predict_details` | 67 C / 6 E / 11 U | 68 C / 6 E / 10 U |
| `predict_guarded_ticket` | 67 C / 1 E / 16 U | 68 C / 1 E / 15 U |

## Limitations and tradeoffs

- **Bosnian and Croatian.** Raw devtest accuracy is 71.3% for `bs` and 73.0% for `hr` (v22: 60.4% and 80.4%); accepted coverage is 2.6% and 5.6%. The pair is not separable from the available data; together they improved, but the split between them moved. **Product decision (2026-12-04):** the product does not need to distinguish the two, so a `bs`↔`hr` swap is a group-level result, not two independent errors. The API still returns both codes; the label set is unchanged. Measured under that rule on the whole devtest (7,499 `bos_Latn`/`hrv_Latn` items incl. prefixes, `tools/report_group_metric.py`): **63.86% raw, 96.28% grouped** (+32.42 pp; 2,431 swaps).
- **English.** Accepted coverage was 65.6% on FLORES full sentences (v22: 64.7%) and 49.4% on CommonLID web lines, because the single global margin floor refused about half of English while most refusals had the right raw answer. The per-language override of 2026-12-14 raises accepted English on FLORES devtest from 1,677 to 3,418 of 3,780 predicted-English rows (44.4% → 90.4%), at about 101 recovered correct answers per new accepted error. On the public test the trade is 1,401 correct against 365 extra errors, and most of those errors are mislabelled English text (see [refusal diagnosis](und-diagnosis.md)). Its confidence remains lower than most languages because other labels' data contains English text; a corpus audit measured 0.16% confidently English rows.
- **Malay and Indonesian.** Accepted coverage is 69.7% for `ms` and 70.6% for `id`; raw accuracy improved for `ms` (95.1% against 91.4%) and fell slightly for `id` (97.8% against 99.0%). The pair is mutually intelligible and remains the largest accepted confusion.
- **Nynorsk.** Nynorsk is not a label; 74.8% of FLORES devtest `nno_Latn` is accepted, almost all as `nb` (owner decision, as in v22).
- **Short text.** The ≤20-character slice is much better than v22 but still the weakest: 93.30% raw, 81.64% accepted coverage.
- **Hard input in general.** Very short text, names, identifiers, code, transliteration, unsupported languages and mixed languages remain difficult. Evaluate accepted accuracy together with coverage on your own data; public benchmarks do not establish accuracy for your application.

## Privacy and licenses

Inference is offline, and cleanup is not a personal-data anonymizer. Software and authored examples use MIT. Weight contributions use CC BY-SA 4.0, subject to the upstream rights and attribution in [MODEL_LICENSE.md](../MODEL_LICENSE.md) and [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

Some training rows come from the MT560 compilation, which includes JW300. Its terms are unclear, and the project owner accepted that risk for this release. Source corpora are not distributed.

## Citation and maintenance

If you reference this release:

```text
Wind-Up Language Recognition, model v23 (2026).
https://github.com/MoviaQ/windup-language-recog
```

[CHANGELOG.md](../CHANGELOG.md) records releases and version history. [Experiments](experiments.md) records the evaluation and selection history behind this checkpoint (Exp F for v23).
