# Head-to-head: v23 against GlotLID v4

This page records a like-for-like comparison on the same items, so the claim
"our 100-code model competes with a 2,000-label model" has a number behind it.

## Protocol

- **Items.** FLORES-200 devtest, the 100 codes in `data/languages.json`, full
  sentences plus 20/50/100-character prefixes, plus the `ckb_Arab`, `prs_Arab`
  and `zho_Hant` variants. 378,502 items.
- **Our model.** Bundled `model.npz` (v23), raw label, no acceptance policy.
- **GlotLID.** Full `model_v4.bin` (747 MB, 2,060 labels), run with fastText on
  the same texts. Predictions were mapped onto our codes with
  `data/glotlid_labels.json`; the mapping is validated against the model's own
  label list.
- **Restricted (SET!).** GlotLID's labels are mapped to our 100 codes and the
  best mapped label wins. This is the scenario where the language set is known,
  the same protocol used for NLLB lid218e in `docs/experiments.md`.
- **Unrestricted (SET?).** GlotLID's own top-1 is used; a label outside our 100
  counts as wrong.
- **Statistics.** Paired bootstrap over FLORES sentences and McNemar's test,
  computed by `tools/evaluate_flores.py`.

## Result

Raw accuracy in percent:

| Slice | v23 | GlotLID v4 restricted | GlotLID v4 unrestricted |
|---|---:|---:|---:|
| full | **99.33** | 99.18 | 99.12 |
| ≤20 | **93.30** | 91.98 | 89.21 |
| 21–50 | **98.57** | 98.17 | 97.65 |
| 51–100 | **99.22** | 99.02 | 98.87 |
| >100 | **99.44** | 99.31 | 99.26 |
| extra variants | 100.00 | 100.00 | 99.41 |

Paired difference, v23 − GlotLID restricted:

| Slice | Difference | 95% CI | p |
|---|---:|---|---:|
| full | +0.16 pp | +0.10..+0.21 | 2.3e-08 |
| ≤20 | **+1.33 pp** | +1.17..+1.47 | 3.3e-68 |
| 21–50 | +0.40 pp | +0.32..+0.48 | 9.5e-24 |
| 51–100 | +0.20 pp | +0.14..+0.25 | 9e-11 |
| >100 | +0.13 pp | +0.07..+0.20 | 2.4e-05 |

Size: v23 is 8.3 MB; GlotLID v4 is 747 MB. In these single-thread runs GlotLID
processed 378,502 items in 48.8 s (about 0.13 ms per item) and v23 measures
0.19 ms per text, so **we win on size, not on speed**.

## Seed caveat

The full-sentence lead is not robust to retraining. A second seed of the v23
recipe (`--seed 43`, same data and flags) is worse than seed 42 on every slice
of the same devtest:

| Slice | seed 43 − seed 42 | 95% CI |
|---|---:|---|
| full | −0.10 pp | −0.14..−0.06 |
| ≤20 | −0.14 pp | −0.27..−0.02 |
| 21–50 | −0.06 pp | −0.12..+0.00 |
| 51–100 | −0.09 pp | −0.14..−0.04 |
| >100 | −0.11 pp | −0.16..−0.06 |

Taking that shift into account, the short-text lead over GlotLID (**+1.33 pp**)
and the 21–50 lead (+0.40 pp) survive, while the full-sentence (+0.16) and
>100 (+0.13) leads are the same size as one bad seed. The honest claim is:
**v23 is reliably better than GlotLID v4 on short and medium texts for these 100
codes; on long text the two are close enough that retraining can flip the sign.**

## What this does not show

- It does not compare the 2,060-label task. GlotLID covers languages we do not
  have labels for; we cannot answer them at all.
- It does not measure web or informal text. Both models are evaluated on clean
  FLORES prose; DIVERS-Bench and CommonLID show every model degrades sharply
  off-domain.
- It does not measure calibration: GlotLID's thresholds are not fitted here, and
  our raw label ignores our acceptance policy.

## Reproduce

```bash
# GlotLID predictions (fastText; see requirements-benchmark.txt)
.venv/bin/python tools/predict_fasttext.py --model model_v4.bin --name glotlid_v4 \
  --flores-dir data/raw_audit/flores200_dataset --split devtest \
  --output reports/glotlid/glotlid_v4_devtest.jsonl --top-k 10

# Paired comparison against the bundled model
.venv/bin/python tools/evaluate_flores.py --flores-dir data/raw_audit/flores200_dataset \
  --split devtest --extra-variants --model model.npz \
  --fasttext-predictions reports/glotlid/glotlid_v4_devtest.jsonl \
  --output reports/glotlid/eval_v23_vs_glotlid.json --workers 4
```

The conclusion for planning: the 100-code task is competitive and ahead on short
text. A general model needs coverage, not another tenth of a point here.
