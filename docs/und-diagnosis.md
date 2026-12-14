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

## Follow-up (2026-12-14): per-language thresholds for 50 languages

The diagnosis above says English is refused about half the time while most of
those refusals had the right raw answer. The same mechanism now applies per
language: a language can carry its own cutoff and margin floor, looked up by the
predicted language, and every other language keeps the global values.

| Gate | v23 global | per language |
| --- | --- | --- |
| `min_confidence` | 0.9366 | 0.50–0.85 |
| `min_margin_by_length` | 0.9160 short / 0.9178 long | — |
| `min_margin_by_language` | — | 0.30–0.90 |

**Fitting rule**, fixed before looking at the numbers to limit overfitting: for
each predicted language with at least 200 `dev` rows, take the loosest point of
the grid confidence {0.50, 0.70, 0.85} × margin {0.30, 0.50, 0.70, 0.90} whose
extra accepted errors stay at or below 5% of the extra accepted correct answers.
Never stricter than the current policy; a language recovering fewer than 10 rows
keeps the global values. Fifty languages qualified, including `en`, `fr`, `de`,
`es`, `it`, `pl`, `ru`, `ar`, `ja`, `nl`, `uk`, `tr`, `fi` and `he`.
Fifty did not, among them `bs`, `hr`, `pt`, `zh`, `hi`, `id`, `ms`, `da`, `sv`,
`sk`, `ko`, `vi` and `th`: for them the recoverable answers come with too many
errors, or there were fewer than ten to recover.

Measured with one scoring pass per text and both policies applied to the same
scores. `dev` is the fitting split; the others are reporting-only.

| Source | Accepted (old → new) | Correct accepted | Accepted errors | Coverage | Accepted precision |
| --- | --- | --- | --- | --- | --- |
| FLORES dev (in-sample) | 337,676 → 342,741 | +4,921 | 323 → 467 | 91.83% → 93.21% | 99.904% → 99.864% |
| FLORES devtest | 344,733 → 349,893 | +4,910 | 342 → 592 | 91.82% → 93.19% | 99.901% → 99.831% |
| CommonLID | 302,773 → 313,644 | +10,254 | 1,084 → 1,701 | 86.39% → 89.49% | 99.642% → 99.458% |
| Public test | 176,442 → 179,940 | +3,017 | 395 → 876 | 93.06% → 94.91% | 99.776% → 99.513% |

The public test is the hardest case: about 6.3 recovered correct answers per new
accepted error, against 19.6 on devtest and 16.6 on CommonLID. Many of those
errors are label noise: spot checks show plainly English text carrying `ig`, `yo`
or `km` WiLI labels (for example “who invented peanut butter, then” labelled
`ig`). The labels cannot separate the two cases, so both numbers are reported.

Raw predictions are unchanged: the weights are byte-identical and only
`__meta__.npy` was rewritten (`tools/set_language_policy.py`). Model SHA-256:
`72ddac8d…` → `43de77e3…`.

Not changed, and still open: `bs`/`hr` refuse 95–97% by design, and `es`, `pt`,
`id`, `ms`, `zh` and `hi` were not tuned because their recoverable answers came
with too many errors. A different error budget would move the boundary.

**Separate defect found while reproducing the report.** The browser demo
(`windup-website/wu-langid.js`) claimed its `ftfy` omission was harmless. It is
not: `ftfy` maps typographic apostrophes to ASCII, so `I won’t …` hashed
differently from `I won't …` and scored 0.924 confidence / 0.892 margin instead
of 0.957 / 0.951 — below the floors, hence `und` on the site for text macOS and
iOS produce by default. The port now maps the same characters. Mojibake repair
is still not ported.



- English is refused about half the time, and most of those refusals had the right raw answer (93% on FLORES devtest, 71% on CommonLID). The cause is the margin floor, not the confidence cutoff.
- `bs`/`hr` refusals are by design: the pair is near-indistinguishable on short text, and refusing is the policy's way of not guessing.
- Refusals whose raw answer was right are the coverage the gate gives up. Recovering them also accepts some of the wrong ones; this table does not say which trade-off is acceptable. That is the U4 decision, and candidates are compared on validation data only (U5), never on devtest or CommonLID.
- CommonLID gold labels are noisier than FLORES, so its "raw top-1 right" count is a lower bound of uncertain size.
