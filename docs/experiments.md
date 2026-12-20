# Experiments

Experimental checkpoints are not the bundled `model.pt`. Each entry names the commit, data, command, selection rule and the single devtest evaluation made after selection.

## Exp A: v21 MLP member architecture on the multidomain corpus

- **Question:** how much do data alone change FLORES results, with the architecture unchanged?
- **Data:** `prepare_multidomain_data.py --cap 50000 --workers 4` with the filters of commit `269d6e5` gives 5,000,000 train rows, 50,000 for each of the 100 codes. FLORES dev and devtest are filtered out of the training data (see [training](training.md)).
- **Model:** single MLP. Configuration is the same as the v21 MLP member: 131,072 buckets, dim 64, hidden 128, 1–5-grams plus words, `ticket_v2`, dropout 0.05, Adam lr 0.003, batch 512.
- **Selection:** macro F1 on FLORES-200 **dev**. Dev contains full sentences and their 20/50/100-character prefixes, 367,729 items (`tools/export_flores_csv.py`).

```bash
.venv/bin/python train_model.py --data-dir data/prepared_v2 --valid-csv reports/flores_dev.csv \
  --model reports/exp_a/model-exp-a.pt --report-dir reports/exp_a --arch mlp --buckets 131072 \
  --embedding-dim 64 --hidden-dim 128 --ngram-max 5 --word-features --preprocessing ticket_v2 \
  --dropout 0.05 --lr 0.003 --batch-size 512 --epochs 12 --patience 4 --threads 4 --encode-workers 4
```

**Dev accuracy per epoch** (4 threads, about 8 minutes per epoch):

| Epoch | Dev accuracy |
|---:|---:|
| 1 | 96.08 |
| 2 | **96.27 (selected)** |
| 3 | 96.20 |
| 4 | 95.96 |
| 5 | 95.84 (learning rate halved) |
| 6 | 95.83 |

Training loss kept falling while dev accuracy fell after epoch 2, so the model overfits the training domains. Early stopping ended the run after epoch 6.

For reference, pooled dev accuracy over the same items is 93.93 for v21 and 96.21 for lid218e (restricted).

### Devtest

The selected checkpoint was evaluated on devtest once. External predictions were the same as in [FLORES benchmark](flores-benchmark.md).

Each cell is accuracy / macro F1 in percent:

| Slice | v21 `model.pt` | Exp A | lid218e restricted |
|---|---|---|---|
| full | 98.51 / 98.52 | 99.14 / 99.12 | 99.13 / 99.10 |
| ≤20 characters | 84.08 / 84.30 | 89.63 / 89.64 | 89.38 / 89.38 |
| 21–50 | 96.22 / 96.24 | 98.04 / 98.03 | 98.03 / 98.00 |
| 51–100 | 98.24 / 98.27 | 99.01 / 99.01 | 99.06 / 99.00 |
| >100 | 98.69 / 98.69 | 99.25 / 99.23 | 99.31 / 99.09 |
| Sorani `ckb_Arab` → ku | 0.00 | 100.00 | 100.00 |

**Paired comparison, Exp A minus lid218e restricted.** The 95% interval comes from a bootstrap over FLORES sentences; the p-value is from McNemar's test.

| Slice | Accuracy difference | 95% interval | McNemar p |
|---|---:|---|---:|
| full | +0.01 pp | −0.04 .. +0.07 | 0.66 |
| ≤20 characters | **+0.26 pp** | +0.06 .. +0.45 | 0.01 |
| 51–100 | −0.05 pp | −0.11 .. +0.02 | 0.13 |
| >100 | −0.06 pp | −0.12 .. +0.00 | 0.051 |

**Reading.**
- On FLORES devtest, Exp A **ties lid218e on full sentences** (no significant difference) and **is significantly better on texts of 20 characters or fewer**.
- It is 34.0 MB, compared with about 1.18 GB for lid218e.
- The largest remaining gaps are hr (F1 0.715 vs 0.734) and nb/da. bs→hr is still the top confusion, with 452 errors.

**Caveats.**
- This is one seed with no seed variance.
- lid218e was tuned on FLORES dev, and Exp A was selected on FLORES dev. Neither number is an out-of-domain measurement.
- Exp A has no acceptance calibration, so its `und` behaviour is not comparable with v21.
- Support-ticket diagnostics in [benchmark](benchmark.md) were not rerun.

### Size and latency

Measured on 2,000 FLORES texts, single thread, with the cache cleared before every call:

| Model | File size | Parameters | Median `predict` |
|---|---|---|---|
| v21 `model.pt` | 67.9 MB | 8.41 M per member (two-member ensemble) | 0.52 ms |
| Exp A | 34.0 MB | 8.41 M | 0.46 ms |

In both models, 99.7% of the parameters are the 131,072 × 64 embedding table.

## Exp B: post-training compression of Exp A

- **Question:** how much smaller can the Exp A checkpoint get without retraining, and what does it cost on FLORES?
- **Method:** `tools/compress_checkpoint.py` rewrites the weights and records `config["weight_storage"]`. `model_from_checkpoint` restores float32 weights at load, so the inference code is unchanged. A checkpoint without the key loads exactly as before, and an unknown value raises.
  - `fp16`: every tensor stored as float16.
  - `int8_rowwise`: the 131,072 × 64 embedding stored as int8 with a symmetric float32 scale per row (`max |w| / 127`). The small hidden and classifier layers stay float32.
- **Scope:** single-model checkpoints only. The tool refuses ensemble checkpoints such as the bundled `model.pt`, refuses already compressed input and never overwrites a file.

```bash
.venv/bin/python tools/compress_checkpoint.py --input reports/exp_a/model-exp-a.pt \
  --output reports/exp_b/model-exp-a-fp16.pt --storage fp16
.venv/bin/python tools/compress_checkpoint.py --input reports/exp_a/model-exp-a.pt \
  --output reports/exp_b/model-exp-a-int8_rowwise.pt --storage int8_rowwise
# for each checkpoint and for --split dev and devtest
.venv/bin/python tools/evaluate_flores.py --flores-dir <flores200_dataset> --split devtest \
  --model reports/exp_b/model-exp-a-int8_rowwise.pt --extra-variants --workers 2 \
  --output reports/exp_b/flores_devtest_int8_rowwise.json \
  --predictions-out reports/exp_b/flores_devtest_int8_rowwise.predictions.jsonl
```

The float32 devtest rerun gave the same prediction as the Exp A record for all 378,502 items.

**FLORES, accuracy / macro F1 in percent.** Dev was used to check the variants. Devtest is reported once.

| Split | Slice | fp32 (Exp A) | fp16 | int8_rowwise |
|---|---|---|---|---|
| dev | full | 99.14 / 99.13 | 99.14 / 99.13 | 99.14 / 99.13 |
| dev | ≤20 | 89.81 / 89.81 | 89.81 / 89.81 | 89.81 / 89.81 |
| dev | 21–50 | 97.96 / 97.94 | 97.96 / 97.94 | 97.96 / 97.95 |
| dev | 51–100 | 99.00 / 99.01 | 99.00 / 99.01 | 99.00 / 99.00 |
| dev | >100 | 99.24 / 99.21 | 99.24 / 99.21 | 99.24 / 99.21 |
| devtest | full | 99.14 / 99.12 | 99.14 / 99.12 | 99.14 / 99.12 |
| devtest | ≤20 | 89.63 / 89.64 | 89.63 / 89.64 | 89.66 / 89.66 |
| devtest | 21–50 | 98.04 / 98.03 | 98.04 / 98.03 | 98.04 / 98.02 |
| devtest | 51–100 | 99.01 / 99.01 | 99.01 / 99.01 | 99.01 / 99.01 |
| devtest | >100 | 99.25 / 99.23 | 99.25 / 99.23 | 99.25 / 99.23 |

**Agreement with fp32 per item.** Counts cover all items, including the `--extra-variants` items.

| Split | Variant | Items | Different predictions | Agreement |
|---|---|---:|---:|---:|
| dev | fp16 | 370,720 | 6 | 99.998% |
| dev | int8_rowwise | 370,720 | 90 | 99.976% |
| devtest | fp16 | 378,502 | 6 | 99.998% |
| devtest | int8_rowwise | 378,502 | 110 | 99.971% |

**Paired accuracy difference, int8_rowwise minus fp32** (`paired_comparison`: bootstrap over sentences, McNemar):

| Split | Slice | Difference | 95% interval | int8-only / fp32-only correct | McNemar p |
|---|---|---:|---|---:|---:|
| dev | full | +0.000 pp | −0.005 .. +0.005 | 3 / 3 | 1 |
| dev | ≤20 | +0.000 pp | −0.012 .. +0.012 | 20 / 20 | 1 |
| devtest | full | +0.000 pp | −0.005 .. +0.006 | 4 / 4 | 1 |
| devtest | ≤20 | +0.021 pp | +0.007 .. +0.036 | 38 / 17 | 0.007 |

Every other slice is within ±0.005 pp with p ≥ 0.27. For fp16 every slice is within ±0.002 pp and p ≥ 0.48.

**Size, load and latency.** Measured with one torch thread while another training job used the same 4-core machine, so absolute times are noisy.

| Variant | File size | Load time (median of 5 reloads, 3 processes) | RSS growth at load | Peak RSS after the first load | Median `predict`, interleaved |
|---|---:|---|---:|---:|---:|
| fp32 | 34.0 MB | 0.12–0.13 s | 37.5 MB | 581 MB | 0.452 ms |
| fp16 | 17.2 MB (−49%) | 0.12–0.18 s | 37.9 MB | 598 MB | 0.432 ms |
| int8_rowwise | 9.4 MB (−72%) | 0.17–0.20 s | 39.0 MB | 623 MB | 0.422 ms |

- Latency comes from 2,000 FLORES texts, three rounds, with all three detectors in one process and each call interleaved across them, cache cleared before every call. The per-process runs gave medians from 0.39 to 0.69 ms with no consistent order.
- Interpreter and torch account for about 512 MB of the RSS.

**Reading.**
- fp16 halves the file and int8_rowwise cuts it by 72%. Neither changes accuracy or macro F1 by more than 0.03 pp on any slice.
- The +0.021 pp for int8 on devtest ≤20 is 55 discordant items out of 101,200. Dev shows 0.000 pp, so it is not evidence that quantization helps.
- **RAM does not shrink.** The weights are dequantized to float32 at load, so resident memory and latency stay as they are for fp32. The load peak is 17–42 MB higher because of the temporary copy.

**Caveats.**
- Only the Exp A single MLP was compressed. `model.pt` (ensemble with a calibrated acceptance policy) is refused, and its `und` behaviour under compression was not measured.
- Smaller RAM would need int8 or float16 kept in memory (an embedding-bag kernel on quantized weights). That was not tried.
- Load times and RSS come from one machine with a competing job. Support-ticket diagnostics were not rerun.

## Exp C: embedding size sweep

**Question.** Can a smaller hash table or a narrower embedding keep Exp A's accuracy?

**Setup.**
- Same data (`data/prepared_v2`), architecture (single MLP, hidden 128, n-grams 1–5 plus words, `ticket_v2`) and optimiser as Exp A.
- Only `--buckets` and `--embedding-dim` change. Each run trains for `--epochs 4 --patience 2`.
- The epoch is chosen on FLORES dev only; all three runs picked epoch 2. Devtest was then evaluated once per checkpoint with `tools/evaluate_flores.py --split devtest --extra-variants`.
- The paired difference against Exp A (bootstrap over sentences, McNemar) uses the per-item predictions of both models.

| Run | Buckets × dim | Parameters | File (fp32) | Dev acc. | Devtest full | Devtest ≤20 | Devtest >100 |
|---|---|---:|---:|---:|---:|---:|---:|
| Exp A | 131,072 × 64 | 8.41 M | 34.0 MB | 96.27 | 99.14 | 89.63 | 99.25 |
| C1 | 65,536 × 64 | 4.22 M | 17.3 MB | 96.02 | 99.05 | 89.05 | 99.16 |
| C2 | 131,072 × 32 | 4.21 M | 17.2 MB | 96.17 | 99.09 | 89.24 | 99.21 |
| C3 | 262,144 × 32 | 8.41 M | 34.0 MB | 96.33 | 99.05 | 89.86 | 99.13 |

**Paired difference against Exp A (devtest, pp):**

| Run | full | ≤20 | >100 |
|---|---|---|---|
| C1 | −0.09 (−0.14..−0.04), p=0.001 | −0.59 (−0.74..−0.42), p=3e-12 | −0.08 (−0.14..−0.02), p=0.006 |
| C2 | −0.04 (−0.10..+0.00), p=0.08 | −0.39 (−0.55..−0.23), p=3e-6 | −0.04 (−0.09..+0.02), p=0.2 |
| C3 | −0.09 (−0.14..−0.04), p=0.001 | +0.23 (+0.07..+0.40), p=0.006 | −0.11 (−0.17..−0.06), p=2e-4 |

**Paired difference against NLLB lid218e, restricted mapping (devtest, pp).** Exp A was +0.01 full and +0.26 on ≤20.

| Run | full | ≤20 |
|---|---|---|
| C1 | −0.07 (−0.13..−0.01), p=0.03 | −0.33 (−0.53..−0.13), p=0.001 |
| C2 | −0.03 (−0.09..+0.03), p=0.33 | −0.13 (−0.34..+0.06), p=0.18 |
| C3 | −0.07 (−0.14..−0.01), p=0.02 | +0.49 (+0.30..+0.68), p=8.5e-7 |

**Latency.** Single-thread median `predict` on the 2,000-text sample, cache cleared before each call. The data build was running on the same machine, so the numbers are noisy.

| Run | Median `predict` |
|---|---:|
| Exp A | 0.41 ms |
| C1 | 0.40 ms |
| C2 | 0.52 ms |
| C3 | 0.35 ms |

Feature hashing dominates the time, so model size does not measurably change latency.

**Reading.**
- Halving the model costs short-text accuracy either way. Halving the buckets (C1) costs more than halving the width (C2); C1 falls significantly below NLLB.
- To make the model smaller, int8 storage of Exp A (Exp B: 9.4 MB, ≤0.03 pp) is clearly better than a smaller architecture.
- Trading width for buckets (C3) improves short text significantly (+0.23 pp vs Exp A, +0.49 pp vs NLLB) but loses 0.1 pp on long text. It is a length trade-off, not a free gain.
- The trade-off points toward more buckets for short inputs. It also motivates separate word and char bags, so words do not share the char-n-gram table. Both are untested.

**Caveats.**
- One seed per configuration; seed variance was not measured. Differences of about 0.05 pp on the full slice may be within it.
- 4 epochs, selected at epoch 2 in every run. All runs overfit after epoch 2, as Exp A did.

## Exp D: three times more data (150k rows per language)

**Question.** Does more data help when the architecture stays the same as Exp A?

**Data.** `prepare_multidomain_data.py --cap 150000 --workers 3 --out data/prepared_v3`, with the same filters and domain mix as Exp A's data.

| | Rows |
|---|---:|
| Train | 14,922,860 |
| Validation | 99,205 |
| `nn` negatives | 20,000 |

- Three labels have less than 150k rows of usable text: bo 107,756, gn 123,237, tn 141,867.
- The manifest records no source errors.
- Rows dropped by filters: 272 FLORES shingle matches, 64,388 held-out matches (exact or shingle), 145,895 markup rows.
- A scan of all rows after `ticket_v2` cleanup found 0 rows with no letters.

**Training.** The configuration and selection are the same as Exp A. Only `--data-dir` changes, and features are streamed (`--stream-workers 3`) because a cache would need about 27 GB.

```bash
.venv/bin/python train_model.py --data-dir data/prepared_v3 --valid-csv reports/flores_dev.csv \
  --model reports/exp_d/model-exp-d.pt --report-dir reports/exp_d --arch mlp --buckets 131072 \
  --embedding-dim 64 --hidden-dim 128 --ngram-max 5 --word-features --preprocessing ticket_v2 \
  --dropout 0.05 --lr 0.003 --batch-size 512 --epochs 6 --patience 2 --threads 2 \
  --encode-workers 3 --stream-workers 3
```

Each epoch took about 41 minutes on 4 cores, and the trainer's peak RSS was 5.2 GB.

| Epoch | Dev accuracy | Dev macro F1 |
|---:|---:|---:|
| 1 | 96.78 | 96.74 |
| 2 | **96.84** | **96.85** (selected) |
| 3 | 96.79 | 96.79 |
| 4 | 96.71 | 96.69 (early stop) |

Exp A's best epoch reached 96.27 dev accuracy.

**FLORES devtest.** One evaluation of the selected checkpoint. Values are accuracy / macro F1.

| Slice | Exp A | Exp D | lid218e restricted |
|---|---|---|---|
| full | 99.14 / 99.12 | **99.27 / 99.26** | 99.13 / 99.10 |
| ≤20 | 89.63 | **91.24 / 91.21** | 89.38 / 89.38 |
| 21–50 | – | **98.32 / 98.30** | 98.03 / 98.00 |
| 51–100 | – | **99.14 / 99.14** | 99.06 / 99.00 |
| >100 | 99.25 / 99.23 | **99.37 / 99.36** | 99.31 / 99.09 |
| extra variants (zho_Hant, prs, ckb) | – | **100.00** | 97.66 |

**Paired difference** (bootstrap over sentences, McNemar):

| Slice | Exp D − lid218e restricted | Exp D − Exp A |
|---|---|---|
| full | +0.15 pp (+0.10..+0.20), p=1.5e-7 | +0.13 pp (+0.09..+0.18), p=5e-8 |
| ≤20 | +1.86 pp (+1.66..+2.04), p=3e-85 | +1.60 pp (+1.45..+1.76), p=2e-92 |
| 21–50 | +0.29 pp (+0.21..+0.37), p=7e-11 | – |
| 51–100 | +0.09 pp (+0.03..+0.15), p=0.003 | – |
| >100 | +0.07 pp (+0.00..+0.12), p=0.03 | +0.13 pp (+0.07..+0.18), p=2e-6 |

Against fastText lid.176 (restricted), the difference is +11.09 pp on full sentences and +19.93 pp on ≤20.

**Hard pairs** (devtest full, F1):

| Language | Exp A | Exp D | lid218e |
|---|---:|---:|---:|
| bs | 0.621 | 0.673 | 0.596 |
| hr | 0.715 | 0.737 | 0.734 |
| ms | 0.946 | 0.951 | 0.953 |
| id | 0.943 | 0.954 | 0.950 |
| nb | 0.984 | 0.991 | 0.996 |
| da | 0.986 | 0.991 | 0.995 |

- The largest remaining confusions are bs→hr (385), hr→bs (193) and ms→id (85).
- Per-language F1 trails lid218e most on sr (−0.009), nb and da (−0.004 each).

**Reading.**
- With the architecture unchanged, three times more data makes the model significantly better than lid218e on every length slice of FLORES-200 devtest for these 100 codes.
- The largest gain is on short texts: +1.86 pp on ≤20 characters.
- The model is also significantly better than Exp A everywhere, so data volume was the main limit.

**Caveats.**
- One seed.
- The lid218e numbers use the restricted mapping onto our 100 codes; see [FLORES benchmark](flores-benchmark.md).
- bs/hr remain at about 0.7 F1. FLORES treats them as separate languages, and their sentences are often hard to tell apart.
- Not done for this checkpoint:
  - acceptance calibration (`und`) and the support-ticket diagnostics (done in Exp E);
  - compression; Exp B suggests int8 would give about 9.4 MB.

## Exp E: acceptance policy for Exp D

> **Release note.** The released v22 policy is **not** the `--negative-scale 1` checkpoint described below. The owner chose to keep Bokmål answers, so v22 uses `--negative-scale 0`, refitted on the int8 network with the numpy runtime; see "v22 release" at the end of this page. The numbers in this section are for the scale-1 checkpoint.

**Question.** Which `und` (abstain) policy should the single Exp D network carry, and how does the calibrated checkpoint compare with v21 on data that never took part in fitting?

**Tool.** `tools/fit_acceptance.py` (commit `a91c6be`). It writes the policy into `checkpoint["calibration"]` in the v21 schema, using only keys that `predict_details` reads (`temperature`, `min_confidence`, `min_confidence_by_language`, `min_confidence_by_language_and_length`, `min_margin_by_length`) plus the `rule` string. Provenance goes into `checkpoint["acceptance_fit"]`: data paths, SHA-256 digests, row counts, overlap removals, the cross-fit table and the git commit.

**Method.**
- **Temperature.** Fitted by NLL on the labelled fitting texts.
- **Thresholds.** Each threshold maximises `correct − 25 × wrong` over the texts it accepts. λ = 25 is the value v21 used, so the last text accepted in any cell has at least 96% precision.
  - Cells with fewer than 200 texts fall back to the next coarser threshold: (language, length) → language → global.
  - Length groups come from `evidence_profile`, so they match inference.
- **Negatives.** Nynorsk texts always count as wrong. Each one weighs 0.41, so the whole Nynorsk set counts as much as one average label (`--negative-scale 1`).
- **Choosing components.** Two-fold cross-fitting decides which components stay. Each candidate is fitted on one half and scored on the other, then the halves swap. FLORES lines are kept together, so all prefixes and all translations of a sentence fall in the same half. The candidate with the highest held-out objective is refitted on all fitting data. On a tie, the simpler candidate wins.
- **Check after writing.** The tool reloads the written checkpoint and compares `predict_details` with its own vectorised simulation on 3,000 fitting texts. 2,988 agreed. The other 12 were float ties at a threshold and were skipped. Any other disagreement would have aborted the run.

**Fitting data.** All of it is allowed by the split policy.

| Source | Rows used |
|---|---:|
| FLORES-200 dev, 100 codes (full sentences + 20/50/100-char prefixes) | 365,313 |
| `data/prepared_v3/valid.csv` | 99,200 |
| Public validation `data/prepared/valid_short.csv` (rebuilt with `prepare_public_data.py` from the local archives) | 100,169 |
| Negatives: FLORES dev `nno_Latn` (full + prefixes) | 3,699 |
| Negatives: fitting half of `prepared_v3/negatives/nn.csv` (stable hash < 0.5) | 9,985 |

- The tool refuses FLORES devtest and any file named `*test*`.
- It also refuses any fitting text whose `text_key` occurs in reporting data: FLORES devtest (all codes and `nno_Latn`) and the public `test_short.csv`.
- 2,427 such overlaps were removed with `--drop-reporting-overlap` and are recorded in the checkpoint. Almost all of them (2,416) are short FLORES dev prefixes that equal devtest prefixes.

**Command.**

```bash
.venv/bin/python tools/fit_acceptance.py --model reports/exp_d/model-exp-d.pt \
  --out reports/exp_d/model-exp-d-calibrated.pt --report reports/exp_e/fit_report.json \
  --flores-dir data/raw_multidomain/flores200_dataset --flores-negative nno_Latn \
  --csv prepared_v3_valid=data/prepared_v3/valid.csv --csv public_valid=data/prepared/valid_short.csv \
  --negatives prepared_v3_nn=data/prepared_v3/negatives/nn.csv \
  --reporting-csv data/prepared/test_short.csv --drop-reporting-overlap --workers 2
```

**Component choice** (held-out halves of the fitting data, both folds summed; coverage and precision over labelled texts):

| Candidate | Held-out objective | Coverage | Accepted precision | Accepted errors | Nynorsk accepted |
|---|---:|---:|---:|---:|---:|
| none | 2,286 | 100.00 | 97.131 | 16,201 | 13,684 / 13,684 |
| global | 379,727 | 87.56 | 99.893 | 527 | 9,788 |
| global + margin | 382,065 | 88.03 | 99.905 | 473 | 9,957 |
| length | 381,101 | 87.79 | 99.906 | 465 | 9,938 |
| length + margin | 382,250 | 87.54 | 99.921 | 392 | 9,878 |
| language | 483,842 | 89.94 | 99.825 | 889 | 90 |
| **language + length** (selected) | **486,716** | **90.43** | 99.827 | 882 | 97 |
| language + length + margin | 486,674 | 90.43 | 99.827 | 884 | 97 |

- **Kept:** per-language and per-(language, length) confidence thresholds. Most of the objective comes from rejecting Nynorsk inside the `nb` cell.
- **Dropped:**
  - Margin floors lower the held-out objective by 42 once the language thresholds are in place. With one softmax, the margin adds nothing beyond confidence.
  - Ensemble agreement does not exist for one network.
  - Lexical single-word tables (`ambiguous_single_words`, `single_word_language`, `word_evidence_case_sensitive`) are not fitted. Only 1,671 fitting texts (0.3%) are a single Latin word. Under the confidence policy their accepted precision is already 99.07% (8 errors), so this data cannot show a benefit. v21's tables came from v21's training vocabulary and were not copied.

**Result of the fit** (in-sample, fitting data):
- Temperature 1.1685.
- Global threshold 0.974. There are 100 per-language thresholds and 180 (language, length) cells.
- Coverage 90.20%, accepted precision 99.902%, 72 / 13,684 Nynorsk texts accepted.

**Reporting-only comparison with v21.** The calibrated Exp D was evaluated once, after the policy was fixed. Commands:

```bash
.venv/bin/python tools/evaluate_flores.py --flores-dir data/raw_multidomain/flores200_dataset --split devtest \
  --extra-variants --model <model> --workers 2 --output <json> --predictions-out <jsonl>
.venv/bin/python tools/evaluate_acceptance.py --model v21=model.pt \
  --model expd_calibrated=reports/exp_d/model-exp-d-calibrated.pt --csv public_test=data/prepared/test_short.csv \
  --negatives prepared_v3_nn=data/prepared_v3/negatives/nn.csv --flores-dir data/raw_multidomain/flores200_dataset \
  --flores-negative nno_Latn --flores-predictions v21=<v21 jsonl> --flores-predictions expd_calibrated=<exp d jsonl> \
  --tickets tests/fixtures/authored_tickets.jsonl --workers 2 --output reports/exp_e/reporting_comparison.json
```

FLORES-200 devtest. Each cell gives coverage / accepted precision (%), accepted errors, and macro FPR of accepted answers (%):

| Slice | Texts | v21 | Exp D calibrated |
|---|---:|---|---|
| full | 101,200 | 93.63 / 99.960, 38, 0.0004 | **95.60 / 99.996, 4, 0.0000** |
| ≤20 | 101,200 | 71.09 / 96.87, 2,252, 0.0225 | **76.38 / 99.52, 369, 0.0037** |
| 21–50 | 101,135 | 88.17 / 99.554, 398, 0.0040 | **93.12 / 99.941, 56, 0.0006** |
| 51–100 | 98,885 | 92.75 / 99.918, 75, 0.0008 | **95.26 / 99.993, 7, 0.0001** |
| >100 | 74,246 | 94.08 / 99.974, 18, 0.0002 | **95.84 / 99.996, 3, 0.0000** |
| extra variants (zho_Hant, prs, ckb) | 3,036 | 69.07 / 95.61, 92 | **99.87 / 100.00, 0** |

Public test (`test_short.csv`, 189,599 rows, rebuilt locally; see caveats). Same cell format:

| Group | Texts | v21 | Exp D calibrated |
|---|---:|---|---|
| all | 189,599 | **95.39** / 99.676, 586, 0.0031 | 91.63 / **99.770, 399, 0.0021** |
| short (≤3 words) | 14,120 | **88.63** / 99.409, 74 | 73.28 / **99.749, 26** |
| long | 175,479 | **95.94** / 99.696, 512 | 93.11 / **99.772, 373** |

- Raw accuracy is 98.10% for v21 and 98.00% for Exp D.
- The public data are v21's own domain: v21 was trained on WiLI/MASSIVE train, while Exp D held these sources' validation and test parts out.

Nynorsk (not a label). Accepted means answered as some label:

| Set | v21 accepted | Exp D calibrated accepted |
|---|---|---|
| Reporting half of `nn.csv` (10,015) | 6,612 (66.0%): nb 6,290, da 128, de 90, sv 50 | **85 (0.85%)**: sv 27, da 17, en 16, is 10, nb 7 |
| FLORES devtest `nno_Latn` (3,777) | 2,506 (66.3%): nb 2,395, da 43 | **19 (0.50%)**: sv 8, is 5, nb 2, da 1 |

Authored tickets (84 rows, AI-authored, not human-verified). C = correct, E = accepted wrong, U = withheld:

| API | v21 | Exp D calibrated |
|---|---|---|
| whole-ticket `predict_details` (= `predict_ticket(allow_uncertain=True)`) | 70 C / 5 E / 9 U | 68 C / 6 E / 10 U |
| `predict_guarded_ticket` | 70 C / 0 E / 14 U | 68 C / 1 E / 15 U |

- Exp D loses two single-language tickets:
  - an English one: raw top-1 `tn` at 0.18;
  - a Czech one: confidence 0.53, below the `cs` threshold.
- The guarded API accepts one mixed error-quote ticket as `de`; v21 withheld it.
- All E come from the 13 mixed or error-quote tickets (gold `und`).

**Reading.**
- On FLORES devtest the calibrated Exp D answers more and is more precise than v21 on every length slice. On ≤20 characters it accepts 6.1× fewer errors at 5.3 pp more coverage.
- Nynorsk is now rejected: 0.5–0.9% accepted, against 66% for v21.
- On the public test, Exp D is more precise but answers 3.8 pp less, mostly on short texts.
- On the tickets, the results are about the same, slightly worse: −2 C, +1 E.

**Caveats.**
- **Bokmål is effectively not answered.** Rejecting Nynorsk costs `nb`: the `nb` short cell rejects everything and the long cell needs confidence 1.0. Bokmål coverage on FLORES devtest full sentences is 0.2%, against 89.1% for v21. The cause is the negative weight, which is a product decision, not something the data can settle. Two alternative checkpoints were fitted with the same tool; their numbers below are cross-fitted on fitting data only, and they were not evaluated on reporting data:

  | `--negative-scale` | Held-out coverage / precision | `nb` held-out coverage | Nynorsk accepted (held out) | File |
  |---:|---|---:|---:|---|
  | 1 (shipped) | 90.43 / 99.827 | 0.7% | 97 / 13,684 | `reports/exp_d/model-exp-d-calibrated.pt` |
  | 0.1 | 90.70 / 99.827 | 18.6% | 831 / 13,684 | `reports/exp_e/model-exp-d-calibrated-nnscale0.1.pt` |
  | 0 (measure only) | 91.42 / 99.823 | 78.5% | 9,604 / 13,684 | `reports/exp_e/model-exp-d-calibrated-nnscale0.pt` |

- **English confidence is low.** On FLORES dev long English sentences, Exp D's median top-1 probability is 0.83; for de it is 0.996. The runner-up is usually a lower-resource label (su, tl, sn, yo, ga), which suggests English text inside those labels' training data. The `en` cells therefore need 0.80 (long) and 0.86 (short), and English coverage is 64.8% on FLORES devtest full sentences (v21: 45.6%). The fix belongs in the training data, not in the policy.
- bs/hr stay almost entirely withheld (1.1–1.4% coverage), as in v21.
- The public splits were rebuilt locally with `prepare_public_data.py` from the same archives (valid 100,173 / test 189,599 rows). v21's documented counts are 100,175 / 189,557, so the files are not byte-identical to v21's; probably different library versions in the cleanup, which was not investigated. Both models were scored on the same rebuilt file.
- FLORES dev was already used to choose Exp D's checkpoint (epoch selection), and now its thresholds as well. Devtest remains untouched by both.
- One fit, one seed, λ fixed in advance at v21's value; no λ sweep was run.
- `tools/fit_acceptance.py` originally computed logits through the torch `LanguageDetector` internals. It now uses the numpy runtime (commit `01bb8d3`); see "v22 release".

## v22 release: numpy runtime, int8 Exp D, Bokmål-keeping policy

**Runtime.** Inference moved from PyTorch to numpy (`numpy_runtime.py`, commit `812d6f8`).

Equivalence was checked item by item. `predict_details` in the previous PyTorch code (`git show adbb11e:language_detector.py`, the parent of `812d6f8`) and in the numpy code ran on every FLORES dev and devtest item: full sentences, 20/50/100-character prefixes, and the zho_Hant/prs_Arab/ckb_Arab variants. That is 370,720 + 378,502 items per model.

| Model | Raw label differences | `und` decision differences | Max probability difference |
|---|---:|---:|---:|
| v21 `model.pt` (ensemble, full v21 policy) | 0 | 0 | 1.8e-6 |
| Exp D fp32 (no policy) | 0 | 0 | 2.0e-6 |
| Exp D int8 (no policy) | 0 | 0 | 2.3e-6 |

**Footprint.** Exp D int8, one measured run: one process, one thread, the 2,000-text latency sample, cache cleared before each call.

| | numpy runtime, `.npz` | PyTorch runtime, `.pt` |
|---|---:|---:|
| Environment on disk | 88 MB (numpy + ftfy + pip) | 5.6 GB (PyTorch with CUDA libraries) |
| Process RSS after load | 56 MB | 560 MB |
| Import / load | 0.06 s / 0.07 s | 1.05 s / 0.11 s |
| Median / p95 latency | 0.43 / 1.0 ms | 0.38 / 0.94 ms (fp32) |

The two equivalence runs were active at the same time, so the latencies are noisy.

**Acceptance policy.** The policy was refitted with `--negative-scale 0` (owner decision: answer Bokmål). It was fitted on the int8 network, so the thresholds see exactly the probabilities the release computes.

```bash
.venv/bin/python tools/compress_checkpoint.py --input reports/exp_d/model-exp-d.pt \
  --output reports/release/model-exp-d-int8.pt --storage int8_rowwise
.venv/bin/python tools/fit_acceptance.py --model reports/release/model-exp-d-int8.pt \
  --out reports/release/model-exp-d-int8-calibrated.pt --report reports/release/fit_report_int8.json \
  --flores-dir data/raw_multidomain/flores200_dataset --flores-negative nno_Latn \
  --csv prepared_v3_valid=data/prepared_v3/valid.csv --csv public_valid=data/prepared/valid_short.csv \
  --negatives prepared_v3_nn=data/prepared_v3/negatives/nn.csv --reporting-csv data/prepared/test_short.csv \
  --drop-reporting-overlap --negative-scale 0 --workers 3
.venv/bin/python tools/export_numpy.py --input reports/release/model-exp-d-int8-calibrated.pt --output model.npz
```

- **Fit result.** The selected components are again language + length, with temperature 1.1680. The cross-fitted held-out coverage / precision is 91.44 / 99.822, against 91.44 / 99.823 for the fp32 refit.
- **Post-write check.** `predict_details` agreed with the tool's simulation on 2,997 texts; 3 float ties were skipped.
- **Recorded git state.** The fit recorded commit `01bb8d3`, with uncommitted changes only in `requirements*.txt`, `setup.sh` and `tools/benchmark_ticket_guard.py`. None of them affect fitting.

**Reporting-only evaluation.** Run once with `tools/evaluate_flores.py --split devtest --extra-variants` and `tools/evaluate_acceptance.py`; files are in `reports/release/`.

| FLORES devtest slice | Raw accuracy v22 / v21 | Coverage v22 / v21 | Accepted precision v22 / v21 | Accepted errors v22 / v21 |
|---|---|---|---|---|
| full | 99.27 / 98.51 | 96.57 / 93.63 | 99.995 / 99.960 | 5 / 38 |
| ≤20 | 91.24 / 84.08 | 77.01 / 71.09 | 99.50 / 96.87 | 388 / 2,252 |
| 21–50 | 98.32 / 96.22 | 94.02 / 88.17 | 99.94 / 99.55 | 56 / 398 |
| 51–100 | 99.14 / 98.24 | 96.23 / 92.75 | 99.99 / 99.92 | 8 / 75 |
| >100 | 99.37 / 98.69 | 96.81 / 94.08 | 99.996 / 99.974 | 3 / 18 |
| variants (zho_Hant, prs, ckb) | 100.00 / 66.67 | 99.87 / 69.07 | 100.00 / 95.61 | 0 / 92 |

The paired comparison against NLLB lid218e (restricted mapping) on raw labels gives:

| Slice | Difference | 95% CI | p |
|---|---|---|---|
| full | +0.14 pp | +0.09..+0.20 | 2.7e-7 |
| ≤20 | +1.86 pp | +1.67..+2.04 | 1.7e-85 |
| 21–50 | +0.29 pp | +0.21..+0.37 | 4.9e-11 |
| 51–100 | +0.09 pp | +0.03..+0.15 | 0.0033 |
| >100 | +0.06 pp | +0.00..+0.12 | 0.034 |

Per-language coverage on FLORES devtest full sentences, v22 / v21 (%):

| Language | Coverage |
|---|---|
| nb | 93.1 / 89.1 |
| da | 92.0 / 87.1 |
| en | 64.7 / 45.6 |
| ms | 68.0 / 35.6 |
| id | 59.5 / 31.1 |
| bs | 1.5 / 4.7 |
| hr | 1.1 / 2.5 |
| sr | 99.5 / 97.2 |

| Other reporting set | v22 | v21 |
|---|---|---|
| Public test, all 189,599 (coverage / precision / errors) | 93.10 / 99.77 / 409 | 95.39 / 99.68 / 586 |
| Public test, ≤3 words, 14,120 | 74.45 / 99.74 / 27 | 88.63 / 99.41 / 74 |
| Nynorsk, FLORES devtest `nno_Latn`, accepted | 70.9% (2,650 as nb) | 66.3% (2,395 as nb) |
| Nynorsk, reporting half of `nn.csv`, accepted | 68.2% (6,696 as nb) | 66.0% (6,290 as nb) |
| Authored tickets, whole-ticket policy (C / E / U) | 68 / 6 / 10 | 70 / 5 / 9 |
| Authored tickets, guarded API (C / E / U) | 68 / 1 / 15 | 70 / 0 / 14 |

**Caveats.**
- **Not rerun for v22:**
  - the historical application diagnostics (not distributed), the locked 64-message sample, and the fastText columns of the ticket benchmark;
  - seed variance and a λ sweep.
- **Shorter answers drop.** On the public test, v22 answers fewer texts of three words or fewer (74.4% against 88.6%). v21 was support-adapted and its policy was fitted on public validation alone.
- **Weak languages.** bs/hr are practically always withheld, and en/ms/id coverage is lower than for other languages.
- **Data provenance.** The training corpus includes OpenLID `mt560` rows (MT560/JW300). The owner accepted that licensing risk for this release.

## Exp F: isolated-word training rows (research E1.0)

**Question.** LiteLID (EMNLP 2026 Findings) reports that training on words split out of sentences improves short inputs without hurting long ones. Does that hold for our encoder, and how much does it move FLORES and the public test?

**Data.** A fresh build of the multidomain corpus, `prepare_multidomain_data.py --cap 150000 --workers 4` into `data/prepared_v3`: 14,922,863 train rows, 99,205 validation, 20,000 `nn` negatives. That is three rows more than the Exp D build; the same filters and sources.

**Model.** Exp D's configuration, unchanged: single MLP, 131,072 buckets × 64, hidden 128, n-grams 1–5 plus words, `ticket_v2`, dropout 0.05, Adam lr 0.003, batch 512.

- **A (control):** Exp D configuration, no augmentation.
- **B (E1.0):** the same, plus `--word-row-share 1.0`. That appends one randomly chosen word (at least 3 characters) for each training row that has one: **+14,302,857 rows**. A word must survive `ticket_v2`, so mojibake such as `ÀüÀï`, which ftfy turns into symbols, never becomes a row.
- Validation is never augmented. The feature-cache key includes the augmentation, so a cached build is not reused across the two runs.

**Training.** Six epochs maximum, patience 2, epoch chosen on FLORES dev macro F1, `--threads 4 --stream-workers 4` on a 12-core M2 Pro. Each epoch took about 17 minutes in both runs: word rows are single words, so encoding them is cheap.

| Epoch | A dev macro F1 | B dev macro F1 |
|---:|---:|---:|
| 1 | 96.81 | 97.25 |
| 2 | 96.83 | 97.24 |
| 3 | **96.87 (selected)** | 97.29 |
| 4 | 96.68 | 97.43 |
| 5 | 96.53 (early stop) | **97.48 (selected)** |
| 6 | – | 97.36 |

**FLORES-200 devtest.** Raw accuracy / macro F1 in percent. Each checkpoint was evaluated once after selection.

| Slice | v22 | A (control) | B (word rows) |
|---|---|---|---|
| full | 99.27 / 99.26 | 99.34 / 99.34 | 99.34 / 99.33 |
| ≤20 | 91.24 / 91.21 | 91.01 / 91.02 | **93.30 / 93.31** |
| 21–50 | 98.32 / 98.30 | 98.43 / 98.43 | **98.57 / 98.56** |
| 51–100 | 99.14 / 99.14 | 99.20 / 99.20 | 99.22 / 99.23 |
| >100 | 99.37 / 99.36 | 99.45 / 99.44 | 99.44 / 99.43 |
| extra variants | 100.00 | 100.00 | 100.00 |

**Paired difference** (bootstrap over sentences, McNemar). Cells are percentage points.

| Slice | B − A | B − v22 |
|---|---|---|
| full | −0.01 (−0.05..+0.03), p=0.72 | **+0.07 (+0.02..+0.11), p=0.002** |
| ≤20 | **+2.28 (+2.14..+2.44), p=3e-206** | **+2.06 (+1.92..+2.21), p=3e-169** |
| 21–50 | +0.14 (+0.07..+0.20), p=2e-05 | +0.25 (+0.18..+0.31), p=7e-13 |
| 51–100 | +0.02 (−0.02..+0.06), p=0.28 | +0.08 (+0.03..+0.12), p=0.001 |
| >100 | −0.01 (−0.05..+0.03), p=0.69 | +0.07 (+0.03..+0.11), p=0.004 |

**Attribution.** A (control, no word rows) versus v22 on the same items: full +0.07 pp (+0.03..+0.12), ≤20 −0.22 pp (−0.36..−0.09). The +0.07 pp full-sentence difference between v23 and v22 is therefore the rebuilt corpus, not the augmentation; the short-text gain is B − A (+2.28 pp at ≤20).

**Public test.** Neither training checkpoint carries an acceptance policy, so every text is answered. Values are raw accuracy at 100% coverage, not accepted precision.

| Model | Raw accuracy | Errors / 189,599 |
|---|---:|---:|
| A | 98.04 | 3,709 |
| B | **98.24** | **3,332** |
| v22 (fitted policy) | 98.00 raw | 409 accepted errors at 93.10% coverage |

B answers 377 more texts correctly than A on the same data.

**Reading.**

- Isolated-word rows reproduce the LiteLID result: **+2.28 pp at ≤20 characters** against the identical control, with no measurable change at 51–100 or above 100 characters. The 21–50 slice gains +0.14 pp.
- Against the shipped v22, B is better on every slice, significantly, including full sentences (+0.07 pp).
- The cost is +14.3 M rows of single words. Encoding them is cheap; an epoch stayed at about 17 minutes. Peak RSS was 3.8 GB, below Exp D's 5.2 GB.
- A is already slightly better than v22 on full sentences (99.34 against 99.27) with the same configuration. The corpus is a rebuild, not the byte-identical file v22 was trained on, so this is retraining variance, not a code change.

**Caveats.**

- One seed per arm. The ≤20 gain is far outside seed noise (p=3e-206, +2.28 pp); the full-sentence difference between A and B is not distinguishable from zero.
- Dev selected the epoch for both arms, so dev is not an out-of-sample measurement. Devtest and the public test were each evaluated once per checkpoint.
- The word rows are derived from the same corpus: this changes the training distribution, it does not add new text or labels.
- Neither A nor B has an acceptance policy, so the public-test comparison is raw accuracy. A product checkpoint still needs `tools/fit_acceptance.py` (Exp E) and int8 compression (Exp B).
- `--word-row-share 1.0` is the only value tested. A smaller share may keep most of the gain at lower cost; that is untested.

### Exp F, calibrated candidate

The B checkpoint was compressed to int8 and fitted with `tools/fit_acceptance.py` using the v22 release recipe (`--negative-scale 0`, FLORES dev, in-corpus validation, public validation, half of the `nn` negatives, reporting overlap dropped: 2,429 rows).

- Temperature **0.9436**.
- Cross-fitting selected **global + margin**, not v22's language + length: held-out objective 503,623 against 503,254 for global alone and 501,963 for language + length. The margin component adds a little here, unlike Exp E.
- In-sample fitting metrics: coverage 92.01%, accepted precision 99.885%, 595 accepted errors out of 564,680 labelled texts.
- The written checkpoint was checked on 3,000 fitting texts; `predict_details` agreed exactly (no float ties).
- `tools/export_numpy.py` produced an 8.3 MB `.npz`; on 300 FLORES dev texts the `.pt` and `.npz` gave identical labels and confidences (0 differences).

**FLORES-200 devtest, calibrated.** Coverage / accepted precision in percent:

| Slice | v22 | B calibrated | Δ coverage |
|---|---|---|---|
| full | 96.57 / 99.995 | 96.70 / 99.99 | +0.13 |
| ≤20 | 77.01 / 99.50 | **81.64 / 99.66** | **+4.63** |
| 21–50 | 94.02 / 99.94 | 93.87 / 99.95 | −0.15 |
| 51–100 | 96.23 / 99.99 | 96.29 / 99.99 | +0.06 |
| >100 | 96.81 / 99.996 | 96.93 / 100.00 | +0.12 |

**Public test.** Same 189,599 texts:

| Model | Coverage | Accepted precision | Accepted errors |
|---|---:|---:|---:|
| v22 | 93.10 | 99.768 | 409 |
| B calibrated | 93.06 | **99.776** | **395** |

**Reading.** The short-text gain survives calibration and turns into coverage: at ≤20 characters the calibrated B answers 4.63 pp more texts than v22 *and* accepts fewer errors per answered text. On the public test it accepts 14 fewer errors at essentially the same coverage. This is a strictly better candidate on these two reporting sets.

**Caveats.** One fit, one seed, λ fixed at v22's 25. Nynorsk is not penalised during fitting (negative scale 0), so 10,096 of 13,684 fitting negatives are still answered, as in v22. The policy is fitted on the int8 network, so it matches the exported `.npz`.

**Release.** The calibrated B checkpoint is the v23 release: `model.npz`, 8,703,439 bytes, SHA-256 `72ddac8df3bf4fe7f46b9e96f2ec60f74274525f0d1941ce1d7f26f51273d423`. Runtime, API and feature pipeline are unchanged from v22; only the weights and the acceptance policy differ.

## Exp G: supervised contrastive term (research E1.3)

**Question.** ConLID (Foroutan et al., EACL 2026) adds a supervised-contrastive term to cross-entropy and reports +3.2 pp out-of-domain for low-resource languages. Does it improve the v23 recipe?

**Setup.** The v23 recipe (Exp F, `--word-row-share 1.0`) plus `--scl-weight 1.0`, `--scl-temperature 0.1`, `--scl-memory 2048`. The contrastive term acts on the 64-dimensional pooled embedding; the classifier head and every other setting are unchanged. Six epochs maximum, patience 2, epoch chosen on FLORES dev. One seed, one weight, one temperature.

| Epoch | C (B + SCL) dev macro F1 | SCL loss | B (control) dev macro F1 |
|---:|---:|---:|---:|
| 1 | 97.07 | 0.98 | 97.25 |
| 2 | 97.09 | 0.80 | 97.24 |
| 3 | 97.17 | 0.82 | 97.29 |
| 4 | 97.35 | 0.86 | 97.43 |
| 5 | **97.43 (selected)** | 0.91 | **97.48 (selected)** |
| 6 | 97.30 | 0.97 | 97.36 |

The contrastive loss fell while the cross-entropy component rose: at epoch 5 the total training loss is 1.35 and SCL 0.91, so CE is about 0.44 against B's 0.40. The two objectives compete for the same 64 dimensions.

**FLORES-200 devtest.** Raw accuracy / macro F1 in percent. C has no acceptance policy, so coverage is 100%.

| Slice | B (v23 weights) | C (B + SCL) |
|---|---|---|
| full | 99.34 / 99.33 | 99.22 / 99.21 |
| ≤20 | 93.30 / 93.31 | 93.24 / 93.23 |
| 21–50 | 98.57 / 98.56 | 98.50 / 98.49 |
| 51–100 | 99.22 / 99.23 | 99.10 / 99.10 |
| >100 | 99.44 / 99.43 | 99.33 / 99.31 |
| extra variants | 100.00 | 100.00 |

**Paired difference, C − B** (bootstrap over sentences, McNemar):

| Slice | Difference | 95% CI | p |
|---|---|---|---|
| full | **−0.12 pp** | −0.16..−0.08 | 6e-08 |
| ≤20 | −0.06 pp | −0.17..+0.05 | 0.31 |
| 21–50 | −0.07 pp | −0.13..−0.01 | 0.036 |
| 51–100 | −0.12 pp | −0.17..−0.08 | 1.4e-07 |
| >100 | −0.11 pp | −0.16..−0.07 | 5.4e-07 |

**Public test** (189,599 texts, all answered):

| Model | Raw accuracy | Errors |
|---|---:|---:|
| B (v23 weights) | **98.24%** | 3,332 |
| C (B + SCL) | 98.07% | 3,662 |

**Reading.**

- E1.3 as configured **does not help**: it loses 0.12 pp on FLORES devtest and 0.17 pp on the public test, and no slice improves significantly. The ≤20 slice is a tie, so the E1.0 gain survives.
- This is not a data-volume problem. The corpus already mixes web, Wikipedia, short sentences and parallel text at 150k rows per language; ConLID's headline gain comes from languages limited to one domain (often the Bible), where domain invariance has headroom. Here it does not.
- The likely causes are capacity and weighting, not the idea itself: ConLID trains a 256-dimensional fastText encoder, while our pooled embedding has 64 dimensions for 100 classes; and `weight 1.0` at `lr 0.003` lets the contrastive gradient compete with cross-entropy (the CE component rises while SCL falls). ConLID also used learning rate 1e-3 and hard negatives by script and domain; this run used soft negatives only.
- Selecting on FLORES dev was not the problem: C is worse on every slice, including the public test.
- If the method is revisited, change one variable at a time: `--embedding-dim 128` (ConLID uses 256) or `--scl-weight 0.1`, not both. The cheaper next lever is E1.2 distillation: E1.0 returned +2.28 pp, E1.3 returned −0.12.

**Caveats.**

- One seed, one weight, one temperature, one embedding width. The result rules out this configuration, not the method.
- No hard-negative mining by script/domain, and no warm-up schedule; either could change the trade-off.
- The SCL implementation is committed but off by default (`--scl-weight 0.0`); v23 does not use it.

## Exp H: 188-language baseline (M1)

**Question.** Does the v23 recipe carry over to 188 labels when every language is capped at 20,000 rows, and where does it stand against GlotLID v4 restricted to the same labels?

**Data.** 188 labels, 3,509,029 training rows and 81,778 in-corpus validation rows. Rows by source after filtering: MADLAD-400 1,429,998, OpenLID-v3 956,964, Wikipedia 765,928, Tatoeba 150,781, WiLI-2018 111,958, MASSIVE 57,372, FineWeb-2 12,353, MaCoCu 9,265, WaC 9,166, OPUS 5,244. 42 labels are below the 20k cap; the three smallest are `apc` (41 rows), `acm` (60) and `ajp` (165), all from Tatoeba only, and the next smallest is `mni` (5,022).

Two OpenLID-v3 tags were excluded from build 4 pending an owner decision: `Vukuzenzele` in `ssw_Latn` and `hkcancor` in `yue_Hant`. Build 4 logged the whole file as a source error for each, so in this corpus `ss` trains on 14,835 rows without OpenLID (MADLAD + Wikipedia) and `yue` on 18,603 with neither OpenLID nor MADLAD (Wikipedia `zh-yue` + Tatoeba). The owner accepted both under CC BY 4.0 on 2026-12-06 (attribution in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)); this report describes the corpus built before that change. `bho` reads Wikipedia `bh`.

**Model.** The v23 recipe unchanged: MLP with 131,072 buckets, 64-dimensional embedding, hidden 128, 5-grams plus word features, `ticket_v2` preprocessing, word rows at share 1.0, dropout 0.05, batch 512, six epochs maximum and patience 2. FLORES dev selects the epoch; devtest is reported once. Best epoch 3 with dev macro F1 88.80; 237 s per epoch on four workers. The fp32 checkpoint is 32.7 MB; the int8 `.npz` export is 8.4 MB and matches fp32 on the headline (93.49 against 93.48 macro F1), with the largest per-label F1 change 0.49 pp.

**Devtest, full sentences** (190,256 items, 188 labels, raw label, no acceptance policy). Accuracy / macro F1 in percent:

| Slice | Ours | GlotLID v4 restricted | GlotLID v4 unrestricted |
|---|---:|---:|---:|
| full | 94.11 / 93.48 | **94.44 / 93.51** | 93.95 / 93.08 |
| ≤20 | 79.80 / 79.19 | **80.95 / 80.34** | 78.16 / 79.28 |
| 21–50 | 91.06 / 90.37 | **91.65 / 90.80** | 90.77 / 90.26 |
| 51–100 | 94.03 / 93.02 | **94.43 / 93.12** | 93.89 / 92.68 |
| >100 | 95.48 / 93.79 | **95.91 / 93.84** | 95.40 / 93.42 |

**Label groups**, recomputed over items whose gold label is in the group; a prediction outside the group is an error for that gold label. This is the population both systems are scored on, so the original 100 labels are comparable with v23:

| Group | Labels | Items | Ours | GlotLID v4 restricted |
|---|---:|---:|---:|---:|
| all declared | 188 | 190,255 | 94.11 / 93.48 | **94.44 / 93.51** |
| trainable (no `acm`/`ajp`/`apc`) | 185 | 187,219 | 95.57 / 95.11 | **95.97 / 95.14** |
| GlotLID-reachable | 183 | 185,195 | 96.17 / 95.80 | **97.02 / 96.57** |
| original 100 | 100 | 101,200 | 98.79 / 98.80 | **99.15 / 99.15** |
| new 88 | 88 | 89,055 | 88.79 / **89.20** | **89.10** / 88.96 |

**Script variants** (FLORES files in a second script, 1,012 items each). Accuracy / F1:

| File | Ours | GlotLID v4 restricted |
|---|---:|---:|
| `ace_Arab` | 97.53 / 98.75 | **99.60 / 99.80** |
| `bjn_Arab` | 96.44 / 98.19 | **99.31 / 99.65** |
| `kas_Deva` | 96.64 / 98.29 | **100.00 / 100.00** |
| `knc_Arab` | 54.25 / 70.34 | **93.48 / 96.63** |
| `min_Arab` | 0.00 / 0.00 | **98.91 / 99.45** |
| `taq_Tfng` | 0.00 / 0.00 | **100.00 / 100.00** |

**Reading.**

- On the 185 labels that can be trained, the two systems are level on macro F1: 95.11 against 95.14 (−0.03 pp), with accuracy 0.40 pp behind (95.57 against 95.97). A second seed (43) reproduces it: 95.08 macro F1, 0.32 pp behind on accuracy. The model that does this is 8.4 MB against GlotLID's 747 MB. That is the M1 result: the recipe transfers, but it is not ahead.
- The 188-label headline (93.48 against 93.51) hides two different effects. `acm`, `ajp` and `apc` score F1 0.00, 0.16 and 0.00 because they have 41–165 rows, and their devtest sentences are mostly predicted `ar`, `ary` or `arz`. That drops `ar` precision to 0.22 while its recall stays 0.96. The 185-label row is the honest head-to-head; 188 is the declared coverage.
- On the 185 trainable labels the ≤20-character slice behaves the same way as the headline: 81.03% accuracy against 82.26%, so the 20k cap hurts short text most, as expected.
- On the 183 labels GlotLID can name, we trail by 0.85 pp accuracy and 0.77 pp F1. That is consistent with data volume: GlotLID trained on far more text per language, and the 20k cap is below what several new labels can supply.
- The cap has a measurable price on the original 100: v23 scored 99.34 / 99.33 on the same items; the 188-label model scores 98.79 / 98.80, a loss of 0.55 / 0.53 pp. M2's raise to 100k rows should recover most of it.
- The largest per-label regressions against GlotLID are `dyu` (F1 2.46 against 83.46; 92% predicted `bm`), `bs` (46.78 against 67.94; `hr` swap), `bm` (62.65 against 83.37; shares `dyu` rows), `taq` (81.73 against 96.95), `kab` (86.52 against 97.49), `kam` (85.31 against 95.79), `cjk` (84.96 against 95.41), `kmb` (87.00 against 97.44) and `mos` (88.18 against 98.44). Most are languages whose corpus is one or two sources.
- `yue` is the worst absolute label: F1 0.098, with 958 of 1,012 devtest sentences predicted `zh`. The `zh-yue` Wikipedia is largely standard written Chinese, and `hkcancor` (10,937 rows in the OpenLID file, the main colloquial source) was missing from this build. Training the label without it teaches `yue` to look like `zh`; the next build includes it.
- `ak` (F1 0.38) and `tw` (0.97) split the same Akan/Twi cluster; `ak` is not reachable in GlotLID, so the 38-point "win" there in the per-label table is not a real comparison.
- Script variants fail exactly where the corpus has no rows in that script: `min_Arab` is predicted `bjn` or `ace`, `taq_Tfng` is predicted `yue` or `zh`, `knc_Arab` splits between `knc` and Arabic. Same-script variants (`ace_Arab`, `bjn_Arab`, `kas_Deva`) are fine. The corpus uses only the primary FLORES script per label, so this is a coverage gap, not a language-confusion gap.
- Int8 export parity holds: 94.11 / 93.49 against 94.11 / 93.48 for fp32, with the largest per-label F1 change 0.49 pp. The release format does not need a separate accuracy budget.

**Caveats.**

- Two seeds (42, 43), both selecting epoch 3 on FLORES dev. On the 185 group the seed spread is 0.08 pp accuracy and 0.03 pp macro F1, so the macro-F1 tie stands; the accuracy gap (−0.40 and −0.32 pp), the 183-label gap (−0.85 and −0.82 pp) and the 0.55–0.71 pp cap cost on the original 100 are outside it. Differences smaller than the seed spread are not claimed.
- No acceptance policy was fitted. Coverage is 100% by construction and the abstention behaviour of the 188-label model is unmeasured.
- The devtest report is from `reports/m1/flores_devtest_188.json` (local, ignored). The committed summary is [m1-baseline-results.json](m1-baseline-results.json); per-label gaps are in [m1-per-label-diff.csv](m1-per-label-diff.csv).

**Next (M2).** Rebuild with `hkcancor` (accepted) and see whether `yue` recovers; keep `dyu` as a label until M2 data shows whether the `bm` confusion is fixable; raise the cap to 100k where the sources allow it; add second-script rows for the six variant files. `acm`/`ajp`/`apc` were later merged into `ar` because no licensed source exists (Exp I).

## Exp I: M2, 100k rows per language

**Question.** Does raising the cap from 20k to 100k rows recover the original 100 labels and widen the lead on the 185 trainable ones?

**Data.** 16,090,728 training segments plus 15,540,316 isolated-word rows, 188 labels, 71,535 in-corpus validation rows. 123 labels reach the 100k cap; the smallest stay `apc` (41), `acm` (61), `ajp` (167), then `mni` (5,101), `shn` (5,438) and `dyu` (8,925). `yue` has 75,395 rows, of which 54,340 (72%) are the `zh-yue` Wikipedia, 7,074 `hkcancor`, 13,744 Tatoeba and 237 `mt560`; `ss` has 82,973.

Four OpenLID-v3 tags that the 100k build touched are now named in the exclusion list instead of aborting their files: `bhojpuri` and `manipuri` are non-commercial; `pilar` (ast, CC0) and `koumankanmtdyufr` (bm, CC BY-SA Dyula-French data under `bam_Latn`) wait for an owner decision. Their labels keep the rows from the other sources.

**Model.** Unchanged recipe, two seeds. Seed 42 selects epoch 2 (dev macro F1 89.51, early stop after epoch 4) and seed 43 selects epoch 5 (89.71, all six epochs); 18.5 minutes per epoch. The int8 export is 8.8 MB, 0.001 pp macro F1 from fp32 with the largest per-label change 0.34 pp.

**Devtest, full sentences** (190,256 items, raw label):

| Slice | Ours | GlotLID v4 restricted | GlotLID v4 unrestricted |
|---|---:|---:|---:|
| full | 94.27 / 93.58 | **94.44 / 93.51** | 93.95 / 93.08 |
| ≤20 | **81.72 / 81.05** | 80.95 / 80.34 | 78.16 / 79.28 |
| 21–50 | **91.81 / 91.08** | 91.65 / 90.80 | 90.77 / 90.26 |
| 51–100 | 94.33 / **93.25** | 94.43 / 93.12 | 93.89 / 92.68 |
| >100 | 95.69 / **93.89** | 95.91 / 93.84 | 95.40 / 93.42 |

**Label groups**, same item-level definition as Exp H:

| Group | Labels | Items | Ours | GlotLID v4 restricted |
|---|---:|---:|---:|---:|
| all declared | 188 | 190,255 | 94.27 / **93.58** | **94.44** / 93.51 |
| trainable | 185 | 187,219 | 95.80 / **95.23** | **95.97** / 95.14 |
| GlotLID-reachable | 183 | 185,195 | 96.23 / 95.73 | **97.02 / 96.57** |
| original 100 | 100 | 101,200 | **99.01** / 98.92 | **99.15 / 99.15** |
| new 88 | 88 | 89,055 | 88.89 / **89.29** | **89.10** / 88.96 |

Paired accuracy difference, ours − GlotLID restricted: 185 labels −0.18 pp (95% CI −0.26..−0.10, p=1.1e-5); 183 labels −0.80 pp (−0.87..−0.72); original 100 −0.14 pp (−0.20..−0.08).

**Script variants.** `taq_Tfng` moves from 0% to 100% because the 100k build finally gives `taq` enough Tifinagh rows (46,989 rows total, both scripts). `min_Arab` stays at 0% — OpenLID has no `min_Arab` file and no other source provides Arabic-script Minangkabau. `knc_Arab` stays at 54%, `ace_Arab` 93.8%.

**Reading.**

- The 5× cap closes most of the accuracy gap on the 185 labels: −0.40 pp at M1 becomes −0.18 (seed 42) and +0.11 (seed 43). Macro F1 moves from 95.11 to 95.23 and 95.61, against GlotLID's 95.14, i.e. +0.09 and +0.47. The two seeds straddle zero on accuracy and bracket a small lead on macro F1, so the honest reading is **level with GlotLID within seed noise**, with a possible small macro-F1 advantage, not a proven lead. The seed spread itself is 0.29 pp accuracy and 0.39 pp macro F1 on the 185 labels.
- Short text flips from behind to ahead: 81.72% against 80.95% at ≤20 characters, where M1 scored 79.80%. The word-row feature is unchanged, so this is data volume.
- The original 100 recover 0.22–0.34 of the 0.55 pp lost at 20k (98.79 → 99.01 and 99.13) but stay 0.21–0.33 pp behind v23 (99.34). v23 had 150k rows and 100 classes; M2 has 100k and 188.
- The 183-label gap is unchanged at about 0.8 pp and is concentrated in a handful of labels with one weak source: `dyu` (3.1 vs 83.5; 8,925 MADLAD rows only), `bs` (39.3 vs 67.9), `taq` (75.9 vs 96.9; the Tifinagh gain cost Latin accuracy), `bm` (63.7 vs 83.4), `kab` (83.7 vs 97.5). More rows of the same kind will not close these.
- `yue` falls to 3.68 (M1: 9.76). At 100k the Wikipedia share of the label rose to 72%, and the FLORES `yue` items are written Chinese: 1,001 of 1,012 sentences contain none of the Cantonese markers (`佢`, `嘅`, `咗`, `唔`, `係`, `喺`). Training on spoken Cantonese cannot move a label whose evaluation text is a written variety; the label should be kept as a documented limitation or dropped, not tuned.
- The Arabic dialect labels behave the same way at 100k: `ar` recall is 99.8 but its F1 is 30.7 because `acm`/`ajp`/`apc`/`ary`/`arz` items are absorbed into it; `arz` drops 24.5 pp and `ajp` 16.2 pp against M1 while their training data stays at 41–165 rows. This is the label-set question, not a model regression.
- `ak` gains 22.6 pp (53,231 rows) and `kmb`, `mos`, `tum`, `umb` gain 5–7 pp: more rows do help labels that have a real corpus.

**Label-set change after M2 (2026-12-07).** `acm`, `ajp` and `apc` are merged into `ar`. The only sources for them were 41–167 Tatoeba sentences; MADAR, the one corpus that covers them properly, is research-only (no modification, no redistribution, no commercial use), and the alternatives are tweets (Twitter terms) or GPL/no-licence corpora. The shipped set is therefore 185 labels (`data/languages-185.json`, `data/flores185_map.json`); their FLORES files stay as variants of `ar` for reporting. The numbers in this section are the 188-label run and stay as the evidence that led to the merge.

**Caveats.**

- Two seeds. On the 185 labels the seed spread is 0.29 pp accuracy and 0.39 pp macro F1; `bs` moves 46.8 → 39.3 and `taq` 81.7 → 75.9 between the two corpora with the same recipe, so per-label differences below ~1 pp are noise. The short-text gain (about 2 pp over M1 on both the 188 and the 185 populations) and the old-100 recovery are larger than the spread; the 0.8 pp deficit on the 183 GlotLID-reachable labels is reproduced by both seeds (−0.80 and −0.59 accuracy).
- No acceptance policy; coverage is 100% by construction.
- The committed summary is [m2-baseline-results.json](m2-baseline-results.json); per-label gaps are in [m2-per-label-diff.csv](m2-per-label-diff.csv). Seed 43's devtest report is in `reports/m2/seed43/` (local, ignored); the committed summary carries both seeds.

## Exp J: CommonLID web-domain evaluation of v23

**Question.** Every number above comes from FLORES (professionally translated prose) or the
public WiLI/MASSIVE set. DIVERS-Bench and CommonLID both show that web text costs LID systems
tens of points. How does the shipped v23 do on human-annotated web lines?

**Data.** CommonLID (`commoncrawl/CommonLID`, Common Crawl Terms of Use, evaluation only —
it is never used for training). 108 JSONL files were downloaded after the owner accepted the
licence: 373,226 usable lines. Tags are ISO 639-3; the GlotLID label map provides the inverse to
our 100 codes, with explicit aliases for macrolanguage tags (`msa`→`ms`, `ara`→`ar`, `swa`→`sw`,
`mlg`→`mg`, `orm`→`om`, `est`→`et`). Without those aliases the first run silently dropped 52k
lines (28k Malay, 16k Arabic) and scored a skewed subset.

**Method.** `tools/evaluate_commonlid.py` loads every line whose gold tag maps to one of our
codes, skips the rest (counted, not hidden), and scores the bundled `model.npz` with
`predict_many`. Letterless lines are counted separately. No acceptance policy is applied: this
is raw top-1 accuracy, not the macro-F1 the CommonLID paper reports.

**Result (2026-12-08, corrected mapping).** 350,463 lines over 57 of our labels:

| Slice | Lines | Value |
|---|---:|---:|
| Raw accuracy | 350,463 | **95.65%** |
| Macro accuracy over labels | 57 | 93.27% |
| Macro F1 over labels | 57 | **85.01%** |
| Coverage with the release policy | 350,463 | 86.39% |
| Accepted precision / errors | 302,675 accepted | **99.64% / 1,084** |
| Skipped, tag outside our 100 | 21,661 (+693 letterless) | — |

Weakest well-represented labels (accuracy / lines): `en` 0.843 / 27,230, `es` 0.904 / 4,218,
`ms` 0.903 / 28,555, `af` 0.875 / 88. Strong: `ar` 0.988 / 42,438.

**Leak check.** CommonLID samples include MADLAD-400 lines and our corpus uses MADLAD-400, so
`tools/check_benchmark_overlap.py` compared the 362,504 clean benchmark keys against
`data/prepared_v3/train.csv`: **1,765 exact matches (0.49%)**. Even if every match were answered
correctly, they cannot explain the level of the score.

**Reading.**

- The web domain costs about 3.7 pp against FLORES devtest full sentences (99.33% raw). That is
  far less than the 30-point drops DIVERS-Bench reports, and consistent with the corpus's 40%
  web share.
- English is the weakest well-represented label: 84.3% on 27,230 web lines. Same failure the v22
  card described, and the same one the E1.1 audit measured; the fix is corpus cleaning.
- With the shipped acceptance policy the model answers 86.4% of mapped web lines at 99.64%
  precision; the policy withholds almost every wrong answer (15,240 raw errors become 1,084
  accepted ones). That is the product-relevant pair for web traffic.
- Accepted coverage on the web is uneven in the same direction as FLORES: `en` 49.4%,
  `ms` 66.2%, `es` 68.9%, `de` 83.2%, `ar` 96.4%. English is the clearest product gap; its raw
  web accuracy is 84.3% and half of English web lines are withheld.
- **Not comparable with published CommonLID numbers.** The paper scores each system over its own
  supported label set across 109 varieties and reports macro-F1 (GlotLID 60.4 over all varieties,
  68.6 on covered ones; OpenLID-v2 47.4 / 68.0). A public harness that runs those systems on
  CommonLID reports raw accuracy (GlotLID 78.5%, OpenLID-v3 74.4%), which is closer to our unit
  but still computed over their full label sets. Our 95.65% covers 57 labels and 94% of them are
  large, well-resourced ones;
  it says "where v23 can name a language on the web, it is usually right", not "v23 beats
  GlotLID on CommonLID".
- 22,354 lines stay outside the label set (e.g. `arg`, `bre`, `arz`, `bik`, `lug`) because the
  100-code model has no such label.

**Caveats.**

- One model, one run. No bootstrap interval or McNemar pairing (there is no second system run on
  the same lines here).
- Accuracy is not macro-F1; the macro accuracy above is a different statistic and should not be
  placed next to the paper's F1 column.
- Raw top-1 only. With the release acceptance policy, coverage would drop and accepted precision
  would rise; that run is not done.

## Exp K: separate word hash range (E2.2-lite), rejected

**Question.** E0.3 measured that every whole-word hash shares its bucket with character
n-grams (99.5% of occurrence mass sits in mixed buckets, zero word-only buckets). Does giving
words their own hash range improve accuracy, especially on short text?

**Setup.** v23 recipe unchanged (Exp F, seed 42, word rows 1.0, 6 epochs, patience 2) plus
`--word-buckets 32768`: word ids are placed in `[131072, 163840)`, so the embedding table grows
from 8,388,608 to 10,485,760 parameters (+2 MB int8). Code on branch
`e22-separate-word-buckets`. FLORES dev selected the epoch; devtest was evaluated once.

**Dev (FLORES dev macro F1), per epoch:** 97.22, 97.25, 97.29, 97.32, **97.41 (selected)**, 97.31.
v23's control reached 97.48 on the same split.

**FLORES-200 devtest, raw accuracy / macro F1 (calibrated candidate in parentheses):**

| Slice | v23 | Exp K | Difference (paired) | 95% CI | p |
|---|---:|---:|---:|---|---:|
| full | 99.34 / 99.33 | 99.28 / 99.27 | **−0.06 pp** | −0.10..−0.01 | 0.014 |
| ≤20 | 93.30 / 93.31 | 93.28 / 93.27 | −0.02 | −0.14..+0.11 | 0.78 |
| 21–50 | 98.57 / 98.56 | 98.51 / 98.51 | −0.05 | −0.12..+0.01 | 0.12 |
| 51–100 | 99.22 / 99.23 | 99.17 / 99.18 | −0.05 | −0.10..−0.00 | 0.062 |
| >100 | 99.44 / 99.43 | 99.40 / 99.39 | −0.04 | −0.09..+0.01 | 0.097 |

Paired bootstrap over sentences and McNemar on 378,502 items (`tools/compare_predictions.py`,
`reports/e22/compare_vs_v23.json`).

**Calibration.** int8 checkpoint refitted with the v22 recipe (`--negative-scale 0`): temperature
0.9795, components language + length, held-out coverage 92.78% / accepted precision 99.845%,
objective 502,808. The v23 fit on the same data scored 503,623 at 92.01 / 99.885.

**Reading.**

- **Rejected.** The separate word range loses 0.06 pp on full sentences (significant) and is
  flat-to-negative on every other slice, while costing 25% more embedding parameters. The E0.3
  collision diagnostic was right about the mechanism but wrong about the payoff: at 131k buckets
  the shared table is not the binding constraint.
- Collisions with 1-grams dominate by frequency, but the mean-pooled signal evidently has enough
  capacity to absorb them.

**Caveats.** One seed (the 0.10 pp full-sentence seed spread means 0.06 pp alone would be weak
evidence; here it is one seed and one config, but the sign is consistent on all five slices).
The build used `--word-buckets 32768` only; 65536 was not tried, and the E2.2 full-vocabulary
variant was not attempted.

## Exp L: GlotLID soft-label distillation, rejected at this weight

**Question.** E1.3 (contrastive term) lost accuracy, but distillation is the better-supported
lever in the LID literature: soft targets from a stronger teacher usually improve both accuracy
and calibration at small model sizes. Does a 35%-coverage GlotLID teacher help v23's encoder?

**Setup.** Teacher probabilities written by `tools/dump_teacher_topk.py`: GlotLID v4 small over
`data/prepared_v3/train.csv`, top-5 classes kept as log-probabilities, **35% stable hash sample**
because a full dump would add ~3 GB to the trainer. 5,219,080 of 14,922,863 rows have a teacher
(rows without one train on plain cross-entropy). Loss `(1−w)·CE + w·T²·KL(teacher‖student)` with
`--distill-weight 0.3 --distill-temp 2.0`. Everything else is the v23 recipe; 3 epochs (night
budget), patience 2. Branch `e12-distillation`.

**Dev (FLORES dev macro F1), per epoch:** **97.13 (selected, epoch 1)**, 97.13, 97.17 (early stop).
Training loss kept falling (0.556 → 0.495) while dev did not improve: the soft targets pulled the
model away from the data.

**FLORES-200 devtest, raw accuracy / macro F1:**

| Slice | v23 | Exp L | Difference (paired) | 95% CI | p |
|---|---:|---:|---:|---|---:|
| full | 99.34 / 99.33 | 99.14 / 99.14 | **−0.19 pp** | −0.24..−0.14 | 2.9e-16 |
| ≤20 | 93.30 / 93.31 | 92.81 / 92.78 | **−0.49 pp** | −0.61..−0.37 | 1.1e-15 |
| 21–50 | 98.57 / 98.56 | 98.31 / 98.30 | −0.26 pp | −0.32..−0.20 | 4.5e-15 |
| 51–100 | 99.22 / 99.23 | 99.06 / 99.07 | −0.16 pp | −0.21..−0.11 | 4.9e-11 |
| >100 | 99.44 / 99.43 | 99.23 / 99.22 | −0.21 pp | −0.26..−0.16 | 1.6e-15 |

**Reading.**

- **Rejected as configured.** Every slice loses significantly; the best epoch is the first, so
  the teacher signal is not adding information the corpus lacks — it is competing with it.
- The teacher covers only 35% of rows and its labels come from the same web data; a denser or
  differently-sourced teacher is untested. Weight 0.3 and temperature 2.0 were the first values
  tried, not tuned.
- This mirrors E1.3: at 64 pooled dimensions and 100 classes, a second objective costs accuracy
  rather than adding robustness. If distillation is revisited, change one variable at a time
  (weight 0.05–0.1 or teacher coverage 100%), not both.

## Exp M: 262,144 buckets at full width (E2.1), rejected

**Question.** Exp C tested 262k buckets only at width 32, where it helped short text and hurt long
text. With full width 64 the capacity question is different: does more hash space help when the
embedding stays wide?

**Setup.** v23 recipe unchanged (seed 42, 6 epochs, patience 2), `--buckets 262144` only. Embedding
16.8M parameters (2× v23); int8 checkpoint ~17 MB. Best epoch 3 (dev macro F1 97.549); devtest
evaluated once.

| Slice | v23 | Exp M | Paired difference | 95% CI | p |
|---|---:|---:|---:|---|---:|
| full | 99.33 | 99.30 | −0.03 pp | −0.08..+0.01 | 0.11 |
| ≤20 | 93.30 | **93.52** | **+0.22 pp** | +0.10..+0.34 | 0.00048 |
| 21–50 | 98.57 | 98.57 | 0.00 | −0.06..+0.06 | 1 |
| 51–100 | 99.22 | 99.21 | −0.01 | −0.06..+0.03 | 0.59 |
| >100 | 99.44 | 99.37 | **−0.07 pp** | −0.12..−0.03 | 0.0027 |

**CommonLID (web, raw top-1, 350,463 lines):** accuracy 95.45% (v23 95.65), macro F1 85.08
(v23 85.01), `en` 83.91 (−0.43 pp), `es` 91.20 (+0.83 pp), `ms` 86.79 (−3.55 pp).

**Reading.** Rejected. The short-text gain is real but the long-text loss is significant, and the
web benchmark shows the cost is not uniform — Malay loses 3.55 pp. Two more megabytes of embedding
for a trade-off the product does not want.

**Caveats.** One seed. No calibration was fitted, so coverage is not comparable.

## Exp N: uniform class weights (E3.4), candidate

**Question.** Training weights each class by `count^-0.5`, which deliberately downweights large
languages. English and Spanish are the largest classes. Does removing that weighting help them?

**Setup.** v23 recipe with `--uniform-loss` only (seed 42). Best epoch 5 (dev macro F1 97.476).
devtest once.

| Slice | v23 | Exp N | Paired difference | 95% CI | p |
|---|---:|---:|---:|---|---:|
| full | 99.33 | 99.32 | −0.02 pp | −0.04..+0.01 | 0.23 |
| ≤20 | 93.30 | 93.28 | −0.02 | −0.10..+0.06 | 0.59 |
| 21–50 | 98.57 | 98.57 | 0.00 | — | 1 |
| 51–100 | 99.22 | 99.20 | −0.02 | −0.05..+0.00 | 0.11 |
| >100 | 99.44 | 99.41 | −0.02 | −0.05..+0.00 | 0.086 |

**CommonLID (web):** accuracy **95.71%** (+0.06), macro F1 **85.54** (+0.53), `en` **84.62**
(+0.28), `es` 90.52 (+0.15), `ms` 90.20 (−0.14), `ar` 98.76 (−0.05).

**Reading.** FLORES is neutral within noise; on the web benchmark it is the best of the three runs
on the headline numbers and lifts English slightly without a visible regression elsewhere. It is a
candidate for the next release, not a proven win: one seed, and the web gain (0.06 pp accuracy) is
below the 0.10 pp seed spread measured on FLORES.

**Caveats.** One seed; no calibration fitted; the calibration recipe would need a refit.

## Exp O: new English and Spanish training rows (E3.5)

**Question.** The licence allowlist leaves 207,320 new English and 569,698 new Spanish rows in
OpenLID-v3 (after dedup against the corpus). Does adding them fix the two priority languages?

**Data.** `data/prepared_v3_enes`: the v23 corpus plus 207,320 `en` and 250,000 (capped) `es` rows;
validation unchanged. 15.38M training rows vs 14.92M. `en` grows 150k → 357k, `es` 150k → 400k.
Sources: `setimes`, `mt560`, `wili2018`; `xlsum` (7.23M rows, CC BY-NC-SA) and `lti` (173k,
owner-excluded) are dropped.

**Training.** v23 recipe, seed 42, best epoch 3 (dev macro F1 97.321).

| Slice | v23 | Exp O | Paired difference | 95% CI | p |
|---|---:|---:|---:|---|---:|
| full | 99.33 | 99.23 | **−0.10 pp** | −0.14..−0.06 | 5.1e-06 |
| ≤20 | 93.30 | 93.21 | −0.09 | −0.20..+0.02 | 0.13 |
| 21–50 | 98.57 | 98.42 | −0.14 pp | −0.21..−0.08 | 4.8e-06 |
| 51–100 | 99.22 | 99.14 | −0.08 pp | −0.12..−0.04 | 0.00097 |
| >100 | 99.44 | 99.33 | −0.11 pp | −0.16..−0.06 | 2.2e-05 |

**CommonLID (web):** accuracy 95.54% (−0.11), macro F1 84.66 (−0.35), `en` **85.99 (+1.65 pp)**,
`es` 90.11 (−0.26), `ms` 91.65 (+1.31).

**Reading.** The English hypothesis is confirmed — more English data raises web accuracy by
1.65 pp — but the model pays for it everywhere else, and Spanish does not move. Not shippable
alone. Exp P (E3.6, running) combines these rows with uniform weights to test whether the English
gain survives without the overall loss.

**Caveats.** One seed. The added rows dilute how much training the other 98 languages receive at
a fixed epoch count, which is the most likely cause of the broad small regression; a longer run or
per-language oversampling would separate that from the data change itself.

## Exp R: CommonVoice short sentences (v24 candidates), not shippable

**Question.** Short text is the weakest slice (`en` ≤20 characters 88.38 F1 vs 99.70 full).
CommonVoice sentences are short, spoken and CC0; do they raise short-text accuracy and, through
it, the overall numbers?

**Corpus.** `tools/augment_commonvoice.py` appends CommonVoice 17.0 sentences (transcripts only,
no audio) to `data/prepared_v3_enes`, after the release cleanup, a duplicate check against the
base corpus and a FLORES guard over **dev and devtest** (exact or 5-word shingle). Two builds:

- `prepared_v24`: 20 languages, at most 50,000 sentences each, 817,329 rows added (en 407,320 and
  es 450,000 total).
- `prepared_v24b`: en and es only, 50,000 each, 100,000 rows added.

**Training.** v23 recipe (bucket 131072, dim 64, hidden 128, n-grams 1–5, word rows 1.0),
`--uniform-loss` (Exp N/P), seed 42, six epochs, patience 2, selection on FLORES dev.

- v24: best epoch 3, dev macro F1 97.447.
- v24b: best epoch 5, dev macro F1 97.444. (v23: 97.48.)

**Results (raw accuracy, no acceptance policy).**

| Source | v23 | v24 (20 langs) | v24b (en/es) |
|---|---:|---:|---:|
| FLORES devtest, full sentences | 99.335% | 99.283% | 99.283% |
| FLORES devtest, ≤20-char prefixes | 93.296% | 93.254% | 93.265% |
| FLORES devtest, `en` gold (of 3,775) | 3,636 | **3,701** | 3,631 |
| Public test (WiLI) | 98.243% | 98.186% | 98.168% |
| CommonLID, accuracy | 95.646% | **95.698%** | 95.490% |
| CommonLID, macro F1 | 85.011 | 84.915 | 84.630 |

**Per-language commonlid changes, v24 − v23:** `es` +2.51 pp, `en` +1.67, `ja` +1.17, `ru` +1.03,
`de` +0.44, `ar` +0.30, `it` +0.28; `pt` −1.07, `ms` −0.43, `zh` −0.25, `id` −0.18.

**Reading.** The English gain is real but conditional: it appeared only when 20 languages received
CommonVoice rows (v24), not when only en/es did (v24b), which is more consistent with run-to-run
variance in the class balance than with a stable data effect. Neither build beats v23 on any
aggregate metric. The losses concentrate in languages that received CommonVoice rows (`da`
−64, `sv` −15, `pt` −14, `ro` −11, `tr` −11 on the public test), which is the dilution Exp O
already named: at a fixed epoch count the added rows change how much the rest of the model is
trained. Two seeds per build would be needed to separate that from noise; that was not run.

**Verdict.** Not shippable. v23 stays the release. The data pipeline is kept
(`tools/augment_commonvoice.py`, PR #11) and the corpora stay on disk for a future attempt that
changes the training schedule as well (for example per-language oversampling or a longer run),
not just the data.

**Not checked.** Seed variance for both builds; a training schedule that compensates for the
added rows; whether larger caps (CommonVoice has 200k–400k sentences for en, fr, de, tr) change
the picture.

## Exp S: v24 release candidate (stages 1–3, two seeds), mixed, not released

**Setup.** Release-checklist step 1 recipe on `data/prepared_v3_enes` (14.92M rows incl. header;
built with `prepare_multidomain_data.py --cap 150000`, en/es enriched): cosine LR with warmup 0.5,
AdamW (weight decay 0.01), SWA over the last 3 epochs, `--uniform-loss --sampling-alpha 0.0
--epoch-rows 15000000`, word rows 1.0, short-span 0.15 (5–40 chars), noise-norm 0.15, six epochs,
seeds 42 and 43. Selection on FLORES **dev** only. v24 here is the stage 1–3 release candidate, not
the CommonVoice builds of Exp R.

**Dev macro F1 (training validation, 367,729 items), per epoch.**

| Epoch | seed 42 | seed 43 |
|---:|---:|---:|
| 1 | 96.90 | 96.96 |
| 2 | 97.24 | 97.26 |
| 3 | 97.37 | 97.44 |
| 4 | 97.43 | 97.43 |
| 5 | 97.52 | 97.48 |
| 6 | **97.55 (selected)** | **97.52 (selected)** |

SWA (epochs 4–6) did not beat the final epoch for either seed (seed 42: 97.52). Seed gap 0.03 pp,
below the 0.3 pp rule. Exp O's v23 control reached 97.48 on the same dev split.

**Selection.** Model soup of the two seeds: 83.65% accuracy on FLORES dev against 99.30% (seed 42)
and 99.28% (seed 43). Independently initialised seeds are not in one basin; soup rejected. Seed 42
selected, compressed to row-wise int8 (dev accuracy unchanged, 99.30%), acceptance fitted with the
`length` policy (temperature 0.9326). Exported to `reports/v24/model-v24.npz`
(SHA-256 `3f05ae4af9c7dd179597ede5d05944eebf3b51dbc0360899f7d15c58d4cdd14f`, not bundled;
`model.npz` is still v23).

**Reporting results, one shot each, v23 → v24.**

| Source | v23 | v24 |
|---|---:|---:|
| FLORES devtest, full, accuracy | 99.33 | 99.28 (−0.05 pp, 95% CI −0.09..−0.01, p=0.015) |
| FLORES devtest, ≤20 chars | 93.30 | 93.57 (+0.27 pp, CI +0.16..+0.39, p=6e-6) |
| FLORES devtest, >100 chars | — | −0.06 pp (p=0.016) |
| Public test (`test_short.csv`), raw accuracy | 98.24 | 98.21 |
| Public test, coverage | 94.91% | 93.39% |
| Public test, accepted precision | 99.51% | 99.77% |
| Public test, accepted errors | 876 | 405 |
| CommonLID, macro F1 (57 labels, 350,463 rows) | 85.01 | 84.52 |
| CommonLID, accuracy | 95.65 | 95.49 |
| CommonLID, accepted precision / coverage | 99.46% / 89.5% | 99.66% / 86.2% |
| CommonLID, accepted errors | 1,701 | 1,015 |
| CommonLID, `en` accuracy (27,230 lines) | 84.34 | 81.88 |
| CommonLID, `es` accuracy (4,218 lines) | 90.37 | 86.49 |
| CommonLID, `pt` accuracy (2,430 lines) | 94.20 | 91.48 |

**Reading.** v24 is more cautious, not better: fewer accepted errors and better very short texts,
slightly worse full-sentence accuracy, lower coverage and worse raw web English/Spanish. The
kanban V24.3 rejection rule (en/es on CommonLID must rise by at least 1.0 pp without a FLORES loss
over 0.1 pp) is not met: en/es fell by 2.5 and 3.9 pp. The cause is not established. Stage 3
(`--sampling-alpha 0.0`) is the main suspect, but stages 1, 2 and the `enes` corpus changed at the
same time.

**Verdict.** Not released; v23 stays. No stage was run in isolation, so no stage is accepted or
rejected on its own evidence.

**Not checked.** Per-stage ablation; grouped `hbs` metric; `.pt` against `.npz` prediction
equality; accepted-FPR on the FLORES negatives; why `en` fell. `pt` in the public test was not
broken down.

**Follow-up (running, `reports/v24b/night_ablate.sh`, 2026-12-19).** Same recipe without
`--sampling-alpha/--epoch-rows`: `nosamp-s43` (running, dev macro F1 97.41 after epoch 3 of 6),
then `nosamp-noaug-s42` (also without the stage 2 augmentation). `nosamp-s42` was killed
(`Killed: 9`, probably memory pressure from another job) and has to be re-run. A first overnight
run on 2026-12-16 disappeared without a trace, cause unknown. Results go to this section.
