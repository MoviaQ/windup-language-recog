# Release checklist — v24 (kanban P6 / V24.5)

Follow every step in order before updating the bundled `model.npz` and tagging a release.
Do not read FLORES `devtest`, CommonLID or the public test split while choosing hyperparameters or checkpoints.
Prerequisite: all v24 training and audit stages (`V24.1`–`V24.4`, including `--sampling-alpha 0.0`, `--epoch-rows`, and `tools/audit_uncertainty.py`) are merged on `main`.

## 1. Train candidates (two seeds for effects < 0.3 pp)

```bash
for seed in 42 43; do
  .venv/bin/python train_model.py \
    --data-dir data/prepared_v3_enes \
    --valid-csv reports/flores_dev.csv \
    --model reports/v24/model-seed${seed}.pt \
    --report-dir reports/v24/seed${seed} \
    --arch mlp --buckets 131072 --embedding-dim 64 --hidden-dim 128 \
    --ngram-max 5 --word-features --preprocessing ticket_v2 \
    --dropout 0.05 --lr 0.003 --batch-size 512 --epochs 6 --patience 6 \
    --lr-schedule cosine --warmup-epochs 0.5 --min-lr-ratio 0.05 \
    --weight-decay 0.01 --swa-epochs 3 \
    --uniform-loss --sampling-alpha 0.0 --epoch-rows 15000000 \
    --word-row-share 1.0 --word-row-min-dominance 0.85 --word-row-max-freq 1000 \
    --short-span-prob 0.15 --short-span-min-chars 5 --short-span-max-chars 40 \
    --noise-norm-prob 0.15 \
    --threads 4 --stream-workers 4 --seed ${seed}
done
```

Optional model soup (verify on FLORES **dev** before keeping), then freeze the selected fp32 checkpoint as `reports/v24/model-selected.pt`:

```bash
.venv/bin/python tools/average_checkpoints.py \
  --inputs reports/v24/model-seed42.pt reports/v24/model-seed43.pt \
  --output reports/v24/model-soup.pt
# Pick the FLORES dev winner (best seed or soup) before compressing:
cp reports/v24/model-soup.pt reports/v24/model-selected.pt
```

## 2. Compress to row-wise int8

```bash
.venv/bin/python tools/compress_checkpoint.py \
  --input reports/v24/model-selected.pt \
  --output reports/v24/model-int8.pt \
  --storage int8_rowwise
```

## 3. Audit uncertainty scores and fit acceptance policy (validation only)

```bash
.venv/bin/python tools/audit_uncertainty.py \
  --model reports/v24/model-int8.pt \
  --csv reports/flores_dev.csv \
  --output reports/v24/uncertainty_dev.json

.venv/bin/python tools/fit_acceptance.py \
  --model reports/v24/model-int8.pt \
  --out reports/v24/model-int8-calibrated.pt \
  --report reports/v24/fit_report.json \
  --flores-dir data/raw_multidomain/flores200_dataset --flores-negative nno_Latn \
  --csv prepared_v3_valid=data/prepared_v3/valid.csv \
  --csv public_valid=data/prepared/valid_short.csv \
  --negatives prepared_v3_nn=data/prepared_v3/negatives/nn.csv \
  --reporting-csv data/prepared/test_short.csv \
  --drop-reporting-overlap --negative-scale 0 --workers 3
```

## 4. Export torch-free `.npz` and run one-shot reporting evaluation

```bash
.venv/bin/python tools/export_numpy.py \
  --input reports/v24/model-int8-calibrated.pt \
  --output model.npz
shasum -a 256 model.npz
```

After selection is frozen, run each reporting benchmark once:

- FLORES-200 `devtest` (`tools/evaluate_flores.py --split devtest --extra-variants`) + paired comparison vs v23 (`tools/compare_predictions.py`) + grouped `hbs` metric (`tools/report_group_metric.py`).
- CommonLID (`tools/evaluate_commonlid.py`, evaluation-only; report covered macro-F1, accuracy, coverage and accepted precision alongside the metric caveat).
- Public test `test_short.csv` (`tools/evaluate_acceptance.py`; note WiLI English label noise on `ig`/`yo`/`km`).
- Update `docs/experiments.md`, `docs/model-card.md`, `tests/test_release_predictions.py` (golden fixture), and `CHANGELOG.md` with the new SHA-256.

## 5. Final verification (after fixture and doc updates)

Verify zero prediction/decision differences between `model-int8-calibrated.pt` and `model.npz`, then run the full test suite and linter:

```bash
.venv/bin/python -m unittest discover -s tests
.venv/bin/ruff check .
```
