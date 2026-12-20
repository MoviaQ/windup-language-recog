# Uncertainty score audit on v23 (kanban U2 / V24.4)

Measured on 2026-12-15 with `tools/audit_uncertainty.py` on the bundled `model.npz` (v23 weights + 2026-12-14 per-language policy; temperature `0.9436`, float32 softmax parity with `LanguageDetector.decide()`). Machine-readable output is committed alongside this note in [uncertainty-audit-v23.json](uncertainty-audit-v23.json).

Zero parameters were fitted; all five scores are computed in one pass and evaluated with tie-invariant metrics (Traub et al., NeurIPS 2024; `research/2026-12-improvement/05-kalibracja-abstencja-ood.md`):
- `AUGRC`: tie-collapsed trapezoid matching `(1 - AUROC_f) * a * (1 - a) + 0.5 * (1 - a)^2`.
- `AURC` / `NAURC`: exact expected risk under uniform random tie-breaking (harmonic sums).
- `Risk@95%` / `Cov@0.5%`: whole tie-block threshold endpoints.

## Provenance

| Artifact | Raw rows | Skipped (out-of-100 labels / letterless) | Evaluated `n` | SHA-256 |
| --- | ---: | ---: | ---: | --- |
| `model.npz` | — | — | — | `43de77e3a313aa3ccddd9b89be89269e56ae87c6f5d304c0797f7371a2aefe29` |
| `valid_short.csv` (local public validation split) | 18,617 | 6,195 / 1 | 12,421 | `6622746c0bd71f997cbd049e733dd463a986da2839cef34da578da37693e8908` |
| `valid.csv` (local public validation split) | 20,234 | 6,427 / 0 | 13,807 | `40d50cd74e37fa263cbead43eab1c4b413babdcd5b063b508862f8d6b12fdd3e` |

Note: these are the local workspace `data/valid_short.csv` and `data/valid.csv` splits filtered to v23's 100 supported language codes (not the larger 100,169-row `data/prepared/valid_short.csv` referenced in `docs/experiments.md`, which is absent in this workspace).

## Commands

```bash
.venv/bin/python tools/audit_uncertainty.py --model model.npz --csv <workspace>/data/valid_short.csv
.venv/bin/python tools/audit_uncertainty.py --model model.npz --csv <workspace>/data/valid.csv
```

## Overall results

### `valid_short.csv` (`n = 12,421`, raw accuracy `97.48%`)

| Score | AUGRC (lower better) | AURC | NAURC | AUROC_f | Risk@95% cov | Cov@0.5% risk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `msp` | **0.001319** | **0.002137** | **0.0730** | **0.9592** | **0.5169%** | 94.67% |
| `margin` (`p1 - p2`) | 0.001355 | 0.002330 | 0.0807 | 0.9577 | 0.5339% | **94.70%** |
| `neg_entropy` | 0.001385 | 0.002363 | 0.0821 | 0.9565 | 0.5339% | 94.56% |
| `rlog` (`z1 - z2`) | 0.001438 | 0.002424 | 0.0845 | 0.9544 | 0.6441% | 94.20% |
| `energy` (`+logsumexp`) | 0.014210 | 0.029503 | 1.1730 | 0.4344 | 2.6017% | 0.02% |

### `valid.csv` (`n = 13,807`, raw accuracy `98.65%`)

| Score | AUGRC (lower better) | AURC | NAURC | AUROC_f | Risk@95% cov | Cov@0.5% risk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `msp` | **0.000604** | **0.001178** | **0.0812** | **0.9614** | 0.1753% | **98.59%** |
| `neg_entropy` | 0.000613 | 0.001250 | 0.0865 | 0.9607 | **0.1677%** | 98.46% |
| `margin` (`p1 - p2`) | 0.000636 | 0.001288 | 0.0894 | 0.9590 | 0.1982% | **98.59%** |
| `rlog` (`z1 - z2`) | 0.000687 | 0.001342 | 0.0935 | 0.9551 | 0.2058% | 98.20% |
| `energy` (`+logsumexp`) | 0.006992 | 0.012241 | 0.9081 | 0.4807 | 1.4028% | 2.92% |

## Complete character-length stratification (AUGRC)

### `valid_short.csv` (all 4 buckets, sum `n = 12,421`)

| Bucket | `n` | Raw acc | `msp` | `margin` | `rlog` | `neg_entropy` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `<=20` chars | 323 | 98.76% | 0.000383 | 0.000345 | **0.000288** | 0.000498 |
| `21-50` chars | 6,458 | 97.49% | **0.001027** | 0.001038 | 0.001113 | 0.001116 |
| `51-100` chars | 5,285 | 97.41% | **0.000876** | 0.000907 | 0.001015 | 0.000884 |
| `>100` chars | 355 | 97.18% | **0.009383** | 0.009831 | 0.009871 | 0.009760 |

### `valid.csv` (all 4 buckets, sum `n = 13,807`)

| Bucket | `n` | Raw acc | `msp` | `margin` | `rlog` | `neg_entropy` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `<=20` chars | 88 | 98.86% | **0.000065** | **0.000065** | **0.000065** | **0.000065** |
| `21-50` chars | 2,045 | 99.27% | 0.000082 | 0.000079 | **0.000076** | 0.000110 |
| `51-100` chars | 2,863 | 99.51% | 0.000022 | 0.000023 | 0.000026 | **0.000021** |
| `>100` chars | 8,811 | 98.23% | **0.000905** | 0.000955 | 0.001019 | 0.000915 |

## Reading

1. **`energy` is ruled out under either sign orientation.** With `+logsumexp`, `AUROC_f` is `0.4344` (`valid_short`) and `0.4807` (`valid`), indicating anti-correlation with correctness; flipping to `-energy` yields `AUROC_f = 0.5656` (`AUGRC ≈ 0.01099`) and `0.5193` (`AUGRC ≈ 0.00649`), which is still 8.3×–10.7× worse AUGRC than `msp`, matching the text-classification warning in `research/2026-12-improvement/05-kalibracja-abstencja-ood.md`.
2. **`msp` leads overall under runtime float32 precision.** Across `msp`, `margin`, and `neg_entropy`, the min-to-max relative AUGRC spread is 5.0% on `valid_short.csv` (`0.001319` → `0.001385`) and 5.3% on `valid.csv` (`0.000604` → `0.000636`), with `msp` lowest overall on both splits.
3. **Short-text `rlog` signal is small and needs FLORES dev confirmation.** `rlog` beats `msp` on `valid_short.csv <=20` (`n = 323`, 4 errors total, `0.000288` vs `0.000383`) and `valid.csv 21-50` (`n = 2,045`, `0.000076` vs `0.000082`), while `msp` leads on `valid_short.csv 21-50` (`n = 6,458`) and all `>100` slices.

## Not checked

- FLORES dev, CommonLID, and the 100k `data/prepared/valid_short.csv` split (not present in this local workspace); rerun the same CLI against those plus T1–T4 OOD layers (`--ood cousins=... --ood code=...`) before changing the release acceptance score.
- Bootstrap confidence intervals across sentences for the `<=20` `rlog` difference (`n = 323` has only 4 errors).
