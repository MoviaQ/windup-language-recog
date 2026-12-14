# Why v23 answers `und` (kanban U1)

Measured on 2026-12-14 with `tools/diagnose_und.py` on `model.npz` (SHA-256 `72ddac8df3bf…`, v23). The tool fits nothing and proposes no threshold; it counts which acceptance conditions each refused text failed, using the same decision as `predict_details` (`LanguageDetector.decide`).

```bash
.venv/bin/python tools/diagnose_und.py --model model.npz \
    --flores-dir data/raw_audit/flores200_dataset --flores-split dev --flores-split devtest \
    --commonlid-dir reports/commonlid --workers 4 --output reports/und_diagnosis_v23.json
```

## Stored policy

| Gate | v23 value |
| --- | --- |
| Temperature | 0.9436 |
| Global confidence cutoff (`min_confidence`) | 0.9366 |
| Margin floor, short texts (≤3 words) | 0.9160 |
| Margin floor, long texts | 0.9178 |
| Per-language / per-language-and-length cutoffs | not present |
| Ambiguous-word and single-word lexical tables | not present |

The margin (top-1 minus top-2 probability) is never larger than the confidence, and never smaller than `2 × confidence − 1`. So a text with confidence below about 0.916 is always refused by the margin floor, whatever the confidence cutoff is, and no refusal can have confidence above about 0.959.

## Refusals by reason

FLORES `dev` is the data the policy was fitted on (in-sample). FLORES `devtest` and CommonLID are reporting-only. Each FLORES source contains full sentences plus 20/50/100-character word prefixes.

| Source | Texts | Refused | Raw top-1 right among refused | Confidence + margin | Margin only | Confidence only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FLORES dev (in-sample) | 367,729 | 30,053 (8.2%) | 21,065 | 27,912 | 2,002 | 139 |
| FLORES devtest | 375,463 | 30,730 (8.2%) | 21,655 | 28,534 | 2,039 | 157 |
| CommonLID | 350,463 | 47,690 (13.6%) | 33,515 | 43,473 | 3,651 | 566 |

In all three sources, more than 98.8% of refusals fail the margin floor. A refusal caused by the confidence cutoff alone is rare (0.5–1.2%). Lowering only the confidence cutoff, globally or per language, would change little; the margin floor is the binding gate.

## Refusals with high confidence

| Source | Refused with confidence ≥0.80 | ≥0.90 | ≥0.95 |
| --- | ---: | ---: | ---: |
| FLORES dev | 12,251 | 5,873 | 614 |
| FLORES devtest | 12,417 | 6,112 | 676 |
| CommonLID | 20,064 | 10,696 | 1,334 |

## Where refusals concentrate

| Source | Language | Texts | Refused | Raw top-1 right among refused |
| --- | --- | ---: | ---: | ---: |
| FLORES devtest | `en` | 3,775 | 2,101 (55.7%) | 1,962 |
| FLORES devtest | `es` | 3,910 | 850 (21.7%) | 727 |
| FLORES devtest | `pl` | 3,815 | 146 (3.8%) | 91 |
| FLORES devtest | `bs` / `hr` | 3,756 / 3,743 | 97.2% / 95.1% | 2,321 / 2,196 |
| FLORES devtest | `id` / `ms` | 3,833 / 3,855 | 47.4% / 44.6% | 1,392 / 1,101 |
| CommonLID | `en` | 27,230 | 13,769 (50.6%) | 9,730 |
| CommonLID | `es` | 4,218 | 1,311 (31.1%) | 962 |

By FLORES devtest slice, 20-character prefixes carry most refusals (18,576 of 101,132 texts), full sentences the fewest (3,339 of 101,200).

## Cost of profiling every text

`decide` now runs `evidence_profile` on every call, also on checkpoints without a length or lexical policy; before this change that work was skipped when no such policy existed. Measured on 2026-12-14 with `model.npz` (v23, SHA-256 `72ddac8df3bf…`) over 1,000 FLORES devtest sentences (140 characters on average), best of five alternating loops with the call stubbed and real: **10–13 µs per text, 2–3% of a 475–490 µs `predict_details`**. The cost is small because this checkpoint preprocesses as `ticket_v2`: `decide` has already normalized the text, so the profile runs only the word and character scan. A checkpoint without that preprocessing normalizes a second time, about 85 µs on the same sentences, so the same call would cost 17%. v23 already paid the 2–3% (its margin floors are length-dependent); a raw checkpoint now pays it too.

## What this does and does not show

- English is refused about half the time, and most of those refusals had the right raw answer (93% on FLORES devtest, 71% on CommonLID). The cause is the margin floor, not the confidence cutoff.
- `bs`/`hr` refusals are by design: the pair is near-indistinguishable on short text, and refusing is the policy's way of not guessing.
- Refusals whose raw answer was right are the coverage the gate gives up. Recovering them also accepts some of the wrong ones; this table does not say which trade-off is acceptable. That is the U4 decision, and candidates are compared on validation data only (U5), never on devtest or CommonLID.
- CommonLID gold labels are noisier than FLORES, so its "raw top-1 right" count is a lower bound of uncertain size.
