# Label-noise audit

`tools/audit_label_noise.py` measures how often a stronger teacher disagrees with
the language label stored in the training corpus. It is experiment **E0.1** in
[research notes](research-notes-2026-12.md) and the input to any teacher-guided
cleaning (E1.1) or distillation (E1.2).

The v22 model card already suspects English text inside other labels' data,
because English confidence is unusually low. This tool turns that suspicion into
a per-language number before anything is retrained.

## What it does

1. Reads one or more training CSVs (`text,language`).
2. Keeps, per language, the rows with the smallest stable BLAKE2b digest, so the
   sample is deterministic and independent of file order
   (`--per-language`, default 200).
3. Scores every sampled row with a fastText teacher (GlotLID v4) and, with
   `--model`, with our own checkpoint.
4. Sorts each row into one of five buckets and writes a report plus a
   reviewable list of disagreements.

| Bucket | Meaning |
| --- | --- |
| `agree` | The teacher's top language is the stored label, at `>= --threshold` (default 0.9) |
| `disagree_supported` | The teacher is confident in a *different* one of our 100 labels |
| `disagree_ambiguous` | Same, but the pair is listed in `--ambiguous-pairs`, so it is not label noise |
| `disagree_unsupported` | The teacher is confident in a language outside our 100 (`nno_Latn`, `yue_Hani`, ...) |
| `uncertain` | No confident evidence either way |

Only the disagreement buckets go into `disagreements.csv`; `uncertain` rows are
counted but not queued for review.

## Ambiguous pairs

Malay and Indonesian, Bosnian/Croatian/Serbian, or Bokmål and Danish are
mutually intelligible enough that a teacher disagreement says more about the
teacher than about the label. Counting those as noise would delete legitimate
rows during cleaning, so declare them:

```bash
--ambiguous-pairs "ms:id,bs:hr,bs:sr,hr:sr,nb:da"
```

Start with that set and extend it from `top_confusions`. The flag is opt-in:
without it every supported disagreement is reported as potential noise.

## Teacher labels

GlotLID labels are ISO 639-3 plus script (`zho_Hans`, `nob_Latn`). Our codes are
ISO 639-1. `data/glotlid_labels.json` maps the 100 codes onto 140 GlotLID v4
labels; several labels per code are summed into one probability, so `fa` can be
split across Persian varieties and `zh` across scripts.

The mapping is checked against the teacher's own label list at startup. A typo
or a GlotLID version change fails loudly instead of silently scoring zero. When
you change GlotLID versions, review that file first.

## Run it

GlotLID is downloaded once; the audit itself needs no network. fastText comes from
the optional, pinned `requirements-benchmark.txt` (the same wheel the ticket
benchmark uses); the tool calls the list form of `model.predict`, which works
under numpy 2 with that wheel.

```bash
.venv/bin/python -m pip install -r requirements-benchmark.txt
curl -L -o models/glotlid_v4_small.bin \
  https://huggingface.co/cis-lmu/glotlid/resolve/main/model_v4_small.bin

.venv/bin/python tools/audit_label_noise.py \
  --csv data/prepared_v3/train.csv \
  --teacher models/glotlid_v4_small.bin \
  --model model.npz \
  --out reports/label_audit \
  --per-language 200
```

`--teacher-top-k` (default 20) caps how many teacher labels are read per row.
Raising it makes the marginalised probability a tighter lower bound for codes
with many variants, at some cost in speed.

## Output

`report.json` records the parameters, input SHA-256s, mapping SHA-256, sampling
counts, totals, per-language rates and the top confusions. Per language:

- `rows`, and one count per bucket;
- `agree_rate`, `suspicious_rate`, `ambiguous_rate`;
- `our_disagrees_with_label`, `both_disagree_with_label` (only with `--model`).

`by_length` repeats the bucket counts for `<=20`, `21-50`, `51-100` and `>100`
characters, with `confident_rate` per slice. Read it before drawing conclusions:
teacher confidence drops sharply on short inputs, so a high `uncertain` share
usually means the sample is short, not that the labels are clean or noisy.

`disagreements.csv` is the human-review queue: grouped by language, confident
disagreements first, with the teacher label and probability, the mapped code, our
own prediction and the first 400 characters of text.

## Split policy

The tool reads training data only. It refuses any input file whose name contains
`test`, and its output belongs in `reports/`, which is ignored by git. Never
point it at FLORES devtest or the public test split: those are reporting-only.

## Limits

- **The teacher is not ground truth.** It is wrong on `bs`/`hr` and `nb`/`nno`
  too. Treat every row as a suspicion to review, not a corrected label.
- **Mass is a lower bound.** Probabilities come from the teacher's top-k, so the
  summed probability for a code can miss variants outside that window.
- **Sampling error.** 200 rows per language estimate a rate, they do not census
  the corpus. Compare rates, not single rows.
- **Mapping is version-specific.** `data/glotlid_labels.json` describes GlotLID v4.
- **No `und` handling.** The audit asks whether the stored label is plausible; it
  does not evaluate the acceptance policy.

A smoke run on ten authored sentences with GlotLID v4 small flagged one English
sentence stored as `su` (`eng_Latn`, 0.982) and one Nynorsk sentence stored as
`nb` (`nno_Latn`, 1.0), and left `bs`/`hr` as `uncertain`.

A 3,600-row rebuild of twelve languages (300 rows each, the same sources, GlotLID
v4 small) gave 46.0% `agree`, 52.3% `uncertain`, 0.97% `disagree_ambiguous`,
0.61% `disagree_supported` and 0.08% `disagree_unsupported`. Uncertainty tracked
length: 69% of `<=20`-character rows against 41% of `>100`. The supported
disagreements concentrated in `sn` (6), `tl` (5) and `ga` (3) and were English
news lines or Wikipedia artifacts stored under those labels; the `ms`/`id` and
`bs`/`hr` cases disappeared into `disagree_ambiguous` once declared. That rebuild
is a smoke check, not the v22 corpus: `--cap 300` changes the domain mix, so run
the audit on `data/prepared_v3/train.csv` before setting cleaning rules.

## Full-corpus run (v3, 2026-12-04)

On the rebuilt `data/prepared_v3/train.csv` (14,922,863 rows), 200 sampled rows
per language with GlotLID v4 small and `--ambiguous-pairs
"ms:id,bs:hr,bs:sr,hr:sr,nb:da"`:

| Bucket | Rows | Share |
|---|---:|---:|
| `agree` | 14,779 | 73.89% |
| `uncertain` | 5,060 | 25.30% |
| `disagree_supported` | 73 | 0.36% |
| `disagree_unsupported` | 62 | 0.31% |
| `disagree_ambiguous` | 26 | 0.13% |

Teacher confidence again tracked length: 56.6% of `<=20`-character rows got a
confident teacher answer, against 84.0% of `>100`.

The supported disagreements were mostly *close* languages, not garbage:

| Label → teacher | Rows |
|---|---:|
| `sn` → `en` | 10 |
| `gl` → `pt` | 3 |
| `lb` → `de` | 3 |
| `tn` → `en` | 3 |
| `tt` → `ru` | 3 |
| `yo` → `en` | 3 |

31 of the 20,000 rows had English as the teacher's confident answer (0.16%), so
English contamination is real but small in this rebuild. The largest single
bucket was `bo` → `dzo_Tibt` (25 rows, 12.5% of Tibetan): Tibetan and Dzongkha
share a script and GlotLID v4 small may be confusing them, so verify with the
full teacher before treating those as mislabels. `zh` → `yue_Hani` (9 rows) is
Cantonese under Standard Chinese, a product decision rather than noise.

This run also exposed a mapping bug: Oromo was mapped only to `hae_Latn`, while
GlotLID labels most of the corpus `gaz_Latn`, and Armenian missed Western
Armenian (`hyw_Armn`). Both are macrolanguages in our label set and now include
their varieties; the earlier 76.5% "noise" rate for `om` was the mapping, not the
corpus.

**Implication for cleaning (E1.1).** At a 0.9 teacher threshold, only about 0.7%
of rows are confident disagreements, and most of that is close-language
confusion that a cleaning rule must not delete. Cleaning alone is unlikely to
move accuracy much; domain robustness and distillation are the larger levers.

## E1.1 English cleaning (2026-12-08)

`tools/clean_english.py` turns this audit into a removal list. Rule (from
research notes E1.1): teacher confident (`teacher_mass >= 0.9`) says `en`,
teacher answer differs from the stored label, and our model also disagrees
with the stored label. Rows whose stored language is in `--ambiguous-pairs`
are held for manual review instead of written to the list.

Dry run on `reports/audit_v3/disagreements.csv` (no `--model`, teacher side
only): 31 `en` candidates — `sn` 10, `tn` 3, `yo` 3, and 1 each in `de`,
`fi`, `ga`, `ig`, `is`, `jv`, `lb`, `nl`, `om`, `su`, `tl`, `uz`, plus `bs`
1 and `id` 1 held for review. With `--model model.npz` (our-model conjunct
enforced, on 400-char truncated texts): 15 safe + 2 held; our model agrees
with the stored label on the other 14, so they stay.

Safety: NOT unconditionally safe — 2 of 31 candidates (`bs` 1, `id` 1) touch
ambiguous pairs. Both read as genuine English fragments on inspection, but
the rule must keep them out of any automatic delete until a human confirms.
Output goes to `reports/audit_v3/to_remove_en.txt` (one `text_key` per line);
`reports/` is git-ignored, nothing is deleted by the tool.

## Human verdict 2026-12-08 (E1.1 held rows)
Both auto-held rows were inspected and are genuine English: the `bs` row
("Sean paul She doesn...") and the `id` row (a photo caption about Egypt's
New Kingdom). Neither is a legitimate `bs`/`id` text, so both are cleared
for removal — pass `--include-ambiguous` when building the removal list.
Total E1.1 removal: 17 rows out of the 20,000-row audit sample (~0.16%
English contamination, too small to move metrics alone; the real lever is
distillation, E1.2).
