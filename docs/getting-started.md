# Getting started

## Install

Python 3.10+ is required. From the repository root:

```bash
./setup.sh
.venv/bin/python language_detector.py predict "Please help me reset my password."
```

The initial installation downloads dependencies; the model checkpoint is bundled. Thereafter normal inference needs no internet connection. `PYTHON=/path/to/python3 ./setup.sh` selects an interpreter, and `VENV_DIR=.venv-custom ./setup.sh` selects a virtual environment directory. Use that directory's Python for subsequent commands.

For Windows or manual installation:

```powershell
py -3 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python language_detector.py predict "Please help me reset my password."
```

## Reuse a detector

```python
from language_detector import LanguageDetector

model = LanguageDetector("model.npz")
code = model.predict("Potrzebuję pomocy ze zmianą hasła.")
codes = model.predict_many(
    [
        "Please reset my password.",
        "Bitte setzen Sie mein Passwort zurück.",
    ],
    batch_size=128,
)
```

Loading weights for every request wastes time. Construct one detector and reuse it. Check `model.languages` for supported codes. Japanese is `ja`; `jp` is a country code.

## Titles and descriptions

```python
code = model.predict_ticket(
    "Account access",
    "Nie mogę wejść na konto po zmianie hasła.",
)
```

The extractor removes recognizable system/mail headers, quoted replies, and some signatures. It prefers a description containing enough letters or words; otherwise it uses the title. Cleanup is heuristic, so inspect extraction behavior for your message formats. The classifier sees at most 2,000 characters after cleanup.

## Confidence and optional uncertainty

```python
result = model.predict_details("I need help opening this file.")
print(result["language"], result["confidence"], result["calibrated"])
code_or_und = model.predict_ticket("Access problem", "Please help me sign in.", allow_uncertain=True)
```

Results contain `language`, `best_language`, `confidence`, `margin`, `uncertain`, `calibrated`, `und_reason`, and `reasons` (plus `top_k` when requested). Confidence is the largest softmax score and margin is the difference between the top two softmax scores, both optionally temperature-scaled from the full unmasked distribution. Passing `allowed_languages=[...]` refuses outputs whose unmasked top-1 is outside the allowlist with `language_not_allowed` without relaxing calibrated thresholds. With no checkpoint calibration, `calibrated` is false and the method always returns its best supported code (unless refused by `allowed_languages`).

The v23 model applies a fitted temperature, a global confidence cutoff and a per-length top-2 margin floor, with per-language overrides for 50 languages (2026-12-14): each carries its own cutoff and margin floor, so obvious text in those languages is accepted instead of refused. Length groups follow `evidence_profile`: more than three words, or at least eight CJK/kana/Hangul characters, counts as long. Older checkpoints can additionally store model-agreement gates, per-length top-2 margin floors and single-word evidence tables, and the runtime still applies them. These rules are not a correctness guarantee.

Older calibrated checkpoints storing only `temperature` and `min_confidence` still use their single threshold. `predict_ticket(..., allow_uncertain=True)` requires calibration and can return `und` for empty cleaned text. This reduces accepted predictions; it does not guarantee an accuracy level or reliably identify unsupported languages. Fit calibration on validation data, and evaluate accuracy together with acceptance coverage on held-out data.

## Errors and performance

Plain `predict` raises `NoLettersError` (`ValueError`) when cleaned input has no letters. `predict_many` validates that every element is a `str` up front, preserves batch length, and returns `"und"` for letterless items instead of aborting the batch. An empty batch returns an empty list, and batch size must be positive.

Inference runs on numpy. Most of the time per text goes to feature hashing in Python, not to the network. Batching with `predict_many` amortizes per-call overhead. Measured latency depends on hardware and text length; benchmark your own workload rather than treating a number as a guarantee.

CLI supports plain output, `--allow-uncertain`, `--json`, `--jsonl`, `--input PATH`, stdin `-`, `--top-k`, and `--allowed-languages`:

```bash
.venv/bin/python language_detector.py predict "My VPN stopped working today. Please reinstall it." --allow-uncertain
.venv/bin/python language_detector.py predict "Proszę o pomoc z dostępem do konta." --json --top-k 3
printf "Hello there\n12345\n" | .venv/bin/python language_detector.py predict - --jsonl
```
