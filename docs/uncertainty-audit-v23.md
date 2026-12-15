# Uncertainty score audit on v23 (kanban U2 / V24.4)

Measured on 2026-12-15 with `tools/audit_uncertainty.py` on the bundled `model.npz` (v23 weights + 2026-12-14 per-language policy; temperature `0.9436`). Zero parameters were fitted; all five scores are computed from one forward pass and evaluated with tie-invariant AUGRC, AURC, NAURC and AUROC_f (Traub et al., NeurIPS 2024; `research/2026-12-improvement/05-kalibracja-abstencja-ood.md`).

## Commands

```bash
.venv/bin/python tools/audit_uncertainty.py --model model.npz --csv <path>/valid_short.csv
.venv/bin/python tools/audit_uncertainty.py --model model.npz --csv <path>/valid.csv
```

## Overall results

### Public validation `valid_short.csv` (`n = 12,421`, raw accuracy `97.48%`)

| Score | AUGRC (lower better) | AURC | NAURC | AUROC_f | Risk@95% cov | Cov@0.5% risk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `msp` | **0.001338** | **0.002315** | **0.0802** | **0.9585** | **0.5169%** | 94.67% |
| `margin` (`p1 - p2`) | 0.001356 | 0.002337 | 0.0810 | 0.9577 | 0.5339% | **94.70%** |
| `neg_entropy` | 0.001385 | 0.002363 | 0.0821 | 0.9565 | 0.5339% | 94.56% |
| `rlog` (`z1 - z2`) | 0.001438 | 0.002424 | 0.0845 | 0.9544 | 0.6441% | 94.20% |
| `energy` (`logsumexp`) | 0.014210 | 0.029503 | 1.1730 | 0.4344 | 2.6017% | 0.02% |

### Public validation `valid.csv` (`n = 13,807`, raw accuracy `98.65%`)

| Score | AUGRC (lower better) | AURC | NAURC | AUROC_f | Risk@95% cov | Cov@0.5% risk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `neg_entropy` | **0.000613** | **0.001250** | **0.0865** | **0.9607** | **0.1677%** | 98.46% |
| `msp` | 0.000620 | 0.001257 | 0.0871 | 0.9602 | 0.1753% | **98.59%** |
| `margin` (`p1 - p2`) | 0.000636 | 0.001279 | 0.0888 | 0.9590 | 0.1982% | **98.59%** |
| `rlog` (`z1 - z2`) | 0.000687 | 0.001342 | 0.0935 | 0.9551 | 0.2058% | 98.20% |
| `energy` (`logsumexp`) | 0.006992 | 0.012241 | 0.9081 | 0.4807 | 1.4028% | 2.92% |

## Stratified by character length (AUGRC)

| Slice | `n` | `msp` | `margin` | `rlog` | `neg_entropy` | `energy` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `valid_short.csv`, `<=20` chars | 323 | 0.000383 | 0.000345 | **0.000288** | 0.000498 | 0.008972 |
| `valid.csv`, `21-50` chars | 2,045 | 0.000082 | 0.000079 | **0.000076** | 0.000110 | 0.004117 |
| `valid.csv`, `51-100` chars | 2,863 | 0.000022 | 0.000023 | 0.000026 | **0.000021** | 0.003200 |
| `valid.csv`, `>100` chars | 8,811 | 0.000932 | 0.000954 | 0.001019 | **0.000915** | 0.009104 |

## Reading

1. **`energy` is ruled out for LID.** On both validation splits its `AUROC_f` is below 0.50 (worse than random), matching the text-classification warning in `research/2026-12-improvement/05-kalibracja-abstencja-ood.md`.
2. **Overall ranking is tight among probability scores.** `msp`, `margin`, and `neg_entropy` sit within ~1–2% relative AUGRC of each other; no single score globally breaks the ceiling seen in `docs/acceptance-experiments.md`.
3. **Short vs long split favours `rlog` on short inputs.** On `<=20` chars (`n = 323`) and `21-50` chars (`n = 2,045`), raw logit margin `rlog` beats `msp`, `margin`, and `neg_entropy` (25% lower AUGRC than `msp` on `<=20` chars), while `msp` / `neg_entropy` edge ahead on `>100` chars.

## Not checked

- FLORES dev and CommonLID (not present in this local workspace); rerun the same CLI against both plus T1–T4 OOD layers (`--ood cousins=... --ood code=...`) before changing the release acceptance score.
- Bootstrap confidence intervals across sentences for the `rlog` short-text advantage (`n = 323` on `<=20` chars has only 4 errors, so verify on FLORES dev `<=20` before adopting).
