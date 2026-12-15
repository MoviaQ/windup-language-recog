"""A compact language classifier using hashed character n-grams.

Inference runs on numpy (numpy_runtime.py). PyTorch is needed only to train
and to read legacy ``.pt`` checkpoints; ``.npz`` release files load without it.
"""

import argparse
import hashlib
import re
import threading
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

import numpy_runtime

BUCKETS = 8192
DEFAULT_MODEL = Path("model.npz")
_word_cache: dict[tuple[str, int], int] = {}
_word_cache_lock = threading.Lock()
# Training-side names kept importable from here; they load PyTorch on first use.
_TORCH_EXPORTS = {
    "batch",
    "LanguageModel",
    "LanguageModelMLP",
    "build_model",
    "train",
    "LanguageModelEnsemble",
    "WEIGHT_STORAGES",
    "ROW_SCALE_SUFFIX",
    "quantize_rowwise_int8",
    "compress_state_dict",
    "decompress_state_dict",
    "model_from_checkpoint",
}


def __getattr__(name):
    if name in _TORCH_EXPORTS:
        import torch_models

        return getattr(torch_models, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class NoLettersError(ValueError):
    """The text has no letter left after cleanup, so it cannot be classified."""


def ngram_bucket(piece: str, buckets: int = BUCKETS) -> int:
    """Hash bucket of one character n-gram (single source of truth)."""
    return int.from_bytes(hashlib.blake2b(piece.encode(), digest_size=8).digest(), "little") % buckets


def word_bucket(word: str, buckets: int = BUCKETS, offset: int = 0) -> int:
    """Hash bucket of one whole word; ``offset`` moves it past the char range."""
    return (
        offset + int.from_bytes(hashlib.blake2b(("\x00W" + word).encode(), digest_size=8).digest(), "little") % buckets
    )


def encode(
    text: str,
    *,
    buckets: int = BUCKETS,
    ngrams: tuple[int, ...] = (1, 2, 3),
    max_length: int = 2000,
    word_features: bool = False,
    preprocessing: str = "none",
    word_repeat: int = 4,
) -> list[int]:
    if not isinstance(word_repeat, int) or isinstance(word_repeat, bool) or word_repeat < 1:
        raise ValueError("Word feature repetition must be a positive integer")
    if preprocessing == "ticket_v2":
        from ticket_text import normalize_ticket_text

        text = normalize_ticket_text(text)
    elif preprocessing != "none":
        raise ValueError(f"Unknown preprocessing: {preprocessing}")
    text = unicodedata.normalize("NFC", text).lower().strip()
    text = text[:max_length]
    if not any(char.isalpha() for char in text):
        raise NoLettersError("Text must contain at least one letter.")
    text = " " + text + " "
    features = [ngram_bucket(text[i : i + n], buckets) for n in ngrams for i in range(len(text) - n + 1)]
    if word_features:
        words = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*", text, flags=re.UNICODE)
        for word in words:
            key = (word, buckets)
            with _word_cache_lock:
                if key not in _word_cache:
                    if len(_word_cache) >= 10000:
                        _word_cache.clear()
                    _word_cache[key] = word_bucket(word, buckets)
                index = _word_cache[key]
            features.extend([index] * word_repeat)
    return features


def encode_batch(texts: list[str], **encoding_options) -> tuple[np.ndarray, np.ndarray]:
    """Flat feature ids and per-text offsets (numpy, int64)."""
    ids: list[int] = []
    offsets: list[int] = []
    for text in texts:
        offsets.append(len(ids))
        ids.extend(encode(text, **encoding_options))
    return np.asarray(ids, dtype=np.int64), np.asarray(offsets, dtype=np.int64)


def _confidence_cutoff(calibration: dict, best: str, length_group: str | None) -> float | None:
    """Global → per-language → per-language-and-length (most specific wins)."""
    value = calibration.get("min_confidence")
    by_language = calibration.get("min_confidence_by_language") or {}
    if best in by_language:
        value = by_language[best]
    by_lang_length = calibration.get("min_confidence_by_language_and_length") or {}
    group_map = by_lang_length.get(best) or {}
    if length_group in group_map:
        value = group_map[length_group]
    return value


def _margin_floor(calibration: dict, best: str, length_group: str | None) -> float | None:
    """Per-length → per-language → per-language-and-length (most specific wins)."""
    by_length = calibration.get("min_margin_by_length") or {}
    value = by_length.get(length_group)
    by_language = calibration.get("min_margin_by_language") or {}
    if best in by_language:
        value = by_language[best]
    by_lang_length = calibration.get("min_margin_by_language_and_length") or {}
    group_map = by_lang_length.get(best) or {}
    if length_group in group_map:
        value = group_map[length_group]
    return value


def load_model(model_path: str | Path):
    """(metadata, numpy model) from a .npz release file or a legacy .pt checkpoint."""
    path = Path(model_path)
    if path.suffix == ".npz":
        return numpy_runtime.load_npz(path)
    try:
        import torch
    except ImportError as error:
        raise ImportError(
            f"{path} is a PyTorch checkpoint; reading it needs PyTorch "
            "(pip install -r requirements-training.txt). Release .npz files do not."
        ) from error
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return numpy_runtime.from_checkpoint(checkpoint)


_CJK_PARTS = ("CJK", "HIRAGANA", "KATAKANA", "HANGUL")
_LATIN = "LATIN"


@lru_cache(maxsize=4096)
def is_cjk_char(char: str) -> bool:
    """True for CJK ideographs, kana and Hangul (cached per character)."""
    name = unicodedata.name(char, "")
    return any(part in name for part in _CJK_PARTS)


@lru_cache(maxsize=4096)
def is_latin_char(char: str) -> bool:
    return _LATIN in unicodedata.name(char, "")


def evidence_profile(text, *, case_sensitive=False, pre_normalized=False):
    """Shared training/runtime profile for lexical evidence; no language labels."""
    if not pre_normalized:
        from ticket_text import normalize_ticket_text

        text = normalize_ticket_text(text)
    words = re.findall(r"[^\W\d_]+", text)
    single = words[0] if len(words) == 1 and all(is_latin_char(c) for c in words[0]) else None
    if single is not None and not case_sensitive:
        single = single.casefold()
    cjk = sum(is_cjk_char(c) for c in text)
    return ("long" if len(words) > 3 or cjk >= 8 else "short"), single


class Decision(NamedTuple):
    """One acceptance decision: the top-1 scores and every condition it failed."""

    best_language: str
    confidence: float
    margin: float
    reasons: tuple[str, ...]
    length_group: str
    calibrated: bool

    @property
    def uncertain(self) -> bool:
        return bool(self.reasons)

    @property
    def details(self) -> dict:
        """The predict_details dict."""
        return {
            "language": "und" if self.uncertain else self.best_language,
            "best_language": self.best_language,
            "confidence": self.confidence,
            "margin": self.margin,
            "uncertain": self.uncertain,
            "calibrated": self.calibrated,
        }


class LanguageDetector:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL):
        meta, self.model = load_model(model_path)
        self.languages = meta["languages"]
        self.encoding_options = numpy_runtime.encoding_options(meta["members"][0]["config"])
        self.calibration = meta.get("calibration", {})
        self._ambiguous_single_words = set(self.calibration.get("ambiguous_single_words", []))
        self._single_word_language = self.calibration.get("single_word_language", {})
        self._cache: dict[str, str] = {}
        self._cache_size = 1000
        self._cache_lock = threading.Lock()

    def clear_cache(self) -> None:
        """Forget memoized predict() results (used by latency measurements)."""
        with self._cache_lock:
            self._cache.clear()

    def _cache_get(self, text: str) -> str | None:
        with self._cache_lock:
            return self._cache.get(text)

    def _cache_put(self, text: str, result: str) -> None:
        with self._cache_lock:
            if len(self._cache) >= self._cache_size:
                self._cache.pop(next(iter(self._cache)))
            self._cache[text] = result

    def predict(self, text: str) -> str:
        cached = self._cache_get(text)
        if cached is not None:
            return cached
        index = int(self.model.logits(*encode_batch([text], **self.encoding_options)).argmax(axis=1)[0])
        result = self.languages[index]
        self._cache_put(text, result)
        return result

    def predict_many(self, texts: list[str], batch_size: int = 128) -> list[str]:
        """Predict a sequence of texts without reloading weights."""
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        results: list[str | None] = [self._cache_get(text) for text in texts]
        pending = [i for i, result in enumerate(results) if result is None]
        for start in range(0, len(pending), batch_size):
            group = pending[start : start + batch_size]
            chunk = [texts[i] for i in group]
            indices = self.model.logits(*encode_batch(chunk, **self.encoding_options)).argmax(axis=1).tolist()
            for pos, index in zip(group, indices):
                language = self.languages[index]
                results[pos] = language
                self._cache_put(texts[pos], language)
        return [result for result in results if result is not None]

    def decide(self, text: str) -> Decision:
        """Score a text and apply the stored acceptance policy.

        The text is refused (``und``) when any condition fails: confidence
        below the cutoff for its language and length group, top-2 margin below
        the floor for its language and length group, an ambiguous or conflicting single
        word, or disagreement between ensemble members. ``reasons`` lists
        every failed condition. Raises ValueError for a text without letters.
        """
        # Clean once and reuse: encode() would clean again, and
        # evidence_profile() would clean a third time.
        normalized = None
        options = self.encoding_options
        if options.get("preprocessing") == "ticket_v2":
            from ticket_text import normalize_ticket_text

            normalized = normalize_ticket_text(text)
            options = {**options, "preprocessing": "none"}
        cleaned = normalized if normalized is not None else text
        logits, agreement = self.model.logits_with_agreement(*encode_batch([cleaned], **options))
        agree = bool(agreement[0])
        temperature = self.calibration.get("temperature", 1.0)
        probabilities = numpy_runtime.softmax(logits / temperature)[0]
        index = int(probabilities.argmax())
        confidence = float(probabilities[index])
        best = self.languages[index]
        if probabilities.size >= 2:
            top2 = np.sort(probabilities)[-2:]
            margin = float(top2[1] - top2[0])
        else:
            margin = confidence
        # Always profiled, also without a length or lexical policy: the
        # diagnostics need the group, and one path is what keeps decide and
        # predict_details in sync. Cost is measured in docs/und-diagnosis.md.
        length_group, single_word = evidence_profile(
            cleaned,
            case_sensitive=self.calibration.get("word_evidence_case_sensitive", False),
            pre_normalized=normalized is not None,
        )
        threshold = _confidence_cutoff(self.calibration, best, length_group)
        lexical_language = self._single_word_language.get(single_word)
        # Per-language floor wins over the length floor: a language whose short
        # texts are routinely refused (en, es) can be told to trust its top-1.
        floor = _margin_floor(self.calibration, best, length_group)
        conditions = (
            ("low_confidence", threshold is not None and confidence < threshold),
            ("low_margin", floor is not None and margin < floor),
            ("ambiguous_word", single_word in self._ambiguous_single_words),
            ("lexical_conflict", lexical_language is not None and lexical_language != best),
            ("disagreement", not agree),
        )
        return Decision(
            best_language=best,
            confidence=confidence,
            margin=margin,
            reasons=tuple(name for name, unmet in conditions if unmet),
            length_group=length_group,
            calibrated=bool(self.calibration),
        )

    def predict_details(self, text: str) -> dict:
        """Return calibrated score details and abstain when evidence is insufficient."""
        return self.decide(text).details

    def predict_guarded_ticket(self, title: str, description: str = "", *, cutoff: float = 0.65) -> str:
        """Optional frozen ticket guard (opt-in only).

        Same input selection as the whole-ticket text (title/description
        via prepare_ticket), whole-ticket vote through predict_details
        acceptance, then one foreign-confident sentence veto at cutoff.
        No extra sentence-level heuristics are applied. It can abstain with
        und when a confident foreign sentence is detected; that is not
        reliable detection of all mixtures (a mixed ticket can still
        answer when no segment clears the cutoff). Works with any
        checkpoint (calibrated or raw); calibration, when present, still
        governs the whole-ticket vote. Letterless input returns und;
        other model errors propagate. Never touches fastText.
        """
        from ticket_guard import (
            RawPrediction,
            TicketPolicy,
            guarded_language,
            prepare_ticket,
        )

        TicketPolicy(name="ticket-guard", sentence_cutoff=cutoff)
        prepared = prepare_ticket(title or "", description or "")
        if not any(char.isalpha() for char in prepared.text):
            return "und"
        whole = self.predict_details(prepared.text)["language"]
        if whole == "und":
            return "und"

        def _raw(sentence: str) -> RawPrediction:
            details = self.predict_details(sentence)
            return RawPrediction(
                best=str(details.get("best_language", "und")),
                confidence=float(details.get("confidence", 0.0)),
                margin=float(details.get("margin", 0.0)),
                agreement=True,
            )

        return guarded_language(whole, prepared.sentences, _raw, float(cutoff))

    def predict_ticket(self, title: str, description: str = "", *, allow_uncertain: bool = False) -> str:
        from ticket_text import extract_ticket_text

        text = extract_ticket_text(title, description)
        if allow_uncertain:
            if not self.calibration:
                raise ValueError("Uncertainty mode requires a calibrated model.")
            try:
                return self.predict_details(text)["language"]
            except ValueError:
                if not any(char.isalpha() for char in text):
                    return "und"
                raise
        return self.predict(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--data", type=Path, default=Path("data/demo.csv"))
    training.add_argument("--model", type=Path, default=Path("model.pt"))
    training.add_argument("--epochs", type=int, default=120)
    prediction = commands.add_parser("predict")
    prediction.add_argument("text")
    prediction.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    prediction.add_argument(
        "--allow-uncertain",
        action="store_true",
        help="Return und when the calibrated acceptance policy rejects the input",
    )
    args = parser.parse_args()
    try:
        if args.command == "train":
            if args.epochs < 1:
                raise ValueError("The number of epochs must be positive.")
            from torch_models import train

            train(args.data, args.model, args.epochs)
        else:
            detector = LanguageDetector(args.model)
            print(
                detector.predict_ticket(args.text, allow_uncertain=True)
                if args.allow_uncertain
                else detector.predict(args.text)
            )
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
