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

## Follow-up (2026-12-14): per-language thresholds for English

The diagnosis above says English is refused about half the time while most of
those refusals had the right raw answer. English now stores its own cutoff and
margin floor, fitted on FLORES `dev` (the same split the v23 policy was fitted
on). Every other language keeps the global values, because both keys are looked
up by the predicted language.

| Gate | v23 global | `en` override |
| --- | --- | --- |
| `min_confidence` | 0.9366 | 0.50 |
| `min_margin_by_length` | 0.9160 short / 0.9178 long | — |
| `min_margin_by_language` | — | 0.30 |

Measured with one scoring pass per text and both policies applied to the same
scores, so only the policy differs. `dev` is the fitting split; `devtest` and
CommonLID are reporting-only and were not used to choose the values.

| Source | Accepted (old → new) | Correct accepted | Accepted errors | Coverage | Accepted precision |
| --- | --- | --- | --- | --- | --- |
| FLORES dev (in-sample) | 337,676 → 339,385 | +1,673 | 323 → 359 | 91.83% → 92.29% | 99.904% → 99.894% |
| FLORES devtest | 344,733 → 346,474 | +1,724 | 342 → 359 | 91.82% → 92.28% | 99.901% → 99.896% |
| CommonLID | 302,773 → 309,763 | +6,855 | 1,084 → 1,219 | 86.39% → 88.39% | 99.642% → 99.607% |
| Public test | 176,442 → 178,208 | +1,401 | 395 → 760 | 93.06% → 93.99% | 99.776% → 99.574% |

The public test is the hardest case: about 3.8 recovered correct answers per new
accepted error, against 101 on FLORES devtest and 51 on CommonLID. Most of that
cost is label noise, not misclassification: of the 524 wrong `en` acceptances,
230 carry confidence ≥0.90 and the top gold labels are `ig`, `yo`, `km`, `ar`,
`te` and `si`; spot checks show plainly English text carrying a non-English
WiLI label (for example “who invented peanut butter, then” labelled `ig`). The
repository's own corpus audit measured 0.16% confidently English rows elsewhere.
Subtract those and the genuine cost is much smaller, but the public test's
labels cannot separate the two cases exactly, so both numbers are reported.

English acceptances rise from 1,677 to 3,418 of 3,780 predicted-English devtest
rows (44.4% → 90.4%). The trade is about 101 recovered correct answers per new
accepted error on devtest and 51 on CommonLID. Raw predictions are unchanged:
the weights are byte-identical and only `__meta__.npy` was rewritten
(`tools/set_language_policy.py`). Model SHA-256: `72ddac8d…` → `52f3d19d…`.

Not changed, and still open: `bs`/`hr` refuse 95–97% by design, and `es` refuses
about 22% of devtest rows with 86% of those refusals having the right raw
answer. The same mechanism applies to them; they were not tuned here.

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
