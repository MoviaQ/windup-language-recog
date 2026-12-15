"""A compact language classifier using hashed character n-grams.

Inference runs on numpy (numpy_runtime.py). PyTorch is needed only to train
and to read legacy ``.pt`` checkpoints; ``.npz`` release files load without it.
"""

import argparse
import hashlib
import json
import re
import sys
import threading
import unicodedata
from collections.abc import Iterable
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
    "batch", "LanguageModel", "LanguageModelMLP", "build_model", "train",
    "LanguageModelEnsemble", "WEIGHT_STORAGES", "ROW_SCALE_SUFFIX", "quantize_rowwise_int8",
    "compress_state_dict", "decompress_state_dict", "model_from_checkpoint",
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
    return int.from_bytes(
        hashlib.blake2b(piece.encode(), digest_size=8).digest(), "little"
    ) % buckets


def word_bucket(word: str, buckets: int = BUCKETS, offset: int = 0) -> int:
    """Hash bucket of one whole word; ``offset`` moves it past the char range."""
    return offset + int.from_bytes(
        hashlib.blake2b(("\x00W" + word).encode(), digest_size=8).digest(), "little"
    ) % buckets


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
    features = [
        ngram_bucket(text[i : i + n], buckets)
        for n in ngrams
        for i in range(len(text) - n + 1)
    ]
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


def resolve_default_model() -> Path:
    """Locate the bundled model: CWD first, then repo directory, then installed data prefix."""
    if DEFAULT_MODEL.exists():
        return DEFAULT_MODEL
    adjacent = Path(__file__).resolve().parent / DEFAULT_MODEL.name
    if adjacent.exists():
        return adjacent
    installed = Path(sys.prefix) / "share" / "windup-language-recog" / DEFAULT_MODEL.name
    if installed.exists():
        return installed
    return DEFAULT_MODEL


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

    best_language: str | None
    confidence: float
    margin: float
    reasons: tuple[str, ...]
    length_group: str
    calibrated: bool
    top_k: tuple[tuple[str, float], ...] | None = None

    @classmethod
    def letterless(cls, text: str, calibrated: bool) -> "Decision":
        reason = "empty_text" if not text.strip() else "no_letters"
        return cls(
            best_language=None,
            confidence=0.0,
            margin=0.0,
            reasons=(reason,),
            length_group="short",
            calibrated=calibrated,
            top_k=None,
        )

    @property
    def uncertain(self) -> bool:
        return bool(self.reasons)

    @property
    def und_reason(self) -> str | None:
        return self.reasons[0] if self.reasons else None

    @property
    def details(self) -> dict:
        """The predict_details dict."""
        result: dict[str, object] = {
            "language": "und" if self.uncertain or self.best_language is None else self.best_language,
            "best_language": self.best_language,
            "confidence": self.confidence,
            "margin": self.margin,
            "uncertain": self.uncertain,
            "calibrated": self.calibrated,
            "und_reason": self.und_reason,
            "reasons": list(self.reasons),
        }
        if self.top_k is not None:
            result["top_k"] = [{"language": code, "confidence": prob} for code, prob in self.top_k]
        return result


class LanguageDetector:
    def __init__(self, model_path: str | Path | None = None):
        resolved = resolve_default_model() if model_path is None else model_path
        meta, self.model = load_model(resolved)
        self.languages = meta["languages"]
        self._language_set = frozenset(self.languages)
        self.encoding_options = numpy_runtime.encoding_options(meta["members"][0]["config"])
        self.calibration = meta.get("calibration", {})
        self._ambiguous_single_words = set(self.calibration.get("ambiguous_single_words", []))
        self._single_word_language = self.calibration.get("single_word_language", {})
        self._cache: dict[bytes, str] = {}
        self._cache_size = 1000
        self._cache_lock = threading.Lock()

    def clear_cache(self) -> None:
        """Forget memoized predict() results (used by latency measurements)."""
        with self._cache_lock:
            self._cache.clear()

    @staticmethod
    def _cache_key(text: str) -> bytes:
        return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()

    def _cache_get(self, text: str) -> str | None:
        key = self._cache_key(text)
        with self._cache_lock:
            return self._cache.get(key)

    def _cache_put(self, text: str, result: str) -> None:
        key = self._cache_key(text)
        with self._cache_lock:
            if len(self._cache) >= self._cache_size:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = result

    def predict(self, text: str) -> str:
        cached = self._cache_get(text)
        if cached is not None:
            if cached == "und":
                raise NoLettersError("Text must contain at least one letter.")
            return cached
        index = int(self.model.logits(*encode_batch([text], **self.encoding_options)).argmax(axis=1)[0])
        result = self.languages[index]
        self._cache_put(text, result)
        return result

    def predict_many(self, texts: list[str], batch_size: int = 128) -> list[str]:
        """Predict a sequence of texts, preserving length and returning 'und' on letterless inputs."""
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        results: list[str] = [""] * len(texts)
        pending: list[int] = []
        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError(f"Expected str at index {index}, got {type(text).__name__}")
            cached = self._cache_get(text)
            if cached is not None:
                results[index] = cached
            else:
                pending.append(index)

        for start in range(0, len(pending), batch_size):
            chunk_positions = pending[start : start + batch_size]
            encodable_positions: list[int] = []
            ids: list[int] = []
            offsets: list[int] = []
            for pos in chunk_positions:
                try:
                    piece = encode(texts[pos], **self.encoding_options)
                except NoLettersError:
                    results[pos] = "und"
                    self._cache_put(texts[pos], "und")
                else:
                    encodable_positions.append(pos)
                    offsets.append(len(ids))
                    ids.extend(piece)
            if not encodable_positions:
                continue
            indices = (
                self.model.logits(np.asarray(ids, dtype=np.int64), np.asarray(offsets, dtype=np.int64))
                .argmax(axis=1)
                .tolist()
            )
            for pos, lang_index in zip(encodable_positions, indices):
                language = self.languages[lang_index]
                results[pos] = language
                self._cache_put(texts[pos], language)
        return results

    def validate_allowed_languages(self, allowed_languages: Iterable[str]) -> frozenset[str]:
        """Validate and normalize an allowlist of supported language codes."""
        if isinstance(allowed_languages, str):
            raise ValueError("allowed_languages must be an iterable of language codes, not a bare string")
        allowed = frozenset(allowed_languages)
        if not allowed:
            raise ValueError("allowed_languages must not be empty")
        unknown = sorted(allowed - self._language_set)
        if unknown:
            raise ValueError(f"Unknown language code(s) in allowed_languages: {unknown}")
        return allowed

    def decide(
        self,
        text: str,
        *,
        allowed_languages: Iterable[str] | None = None,
        top_k: int | None = None,
    ) -> Decision:
        """Score a text and apply the stored acceptance policy.

        The text is refused (``und``) when any condition fails: confidence
        below the cutoff for its language and length group, top-2 margin below
        the floor for its language and length group, an ambiguous or conflicting single
        word, disagreement between ensemble members, or top-1 outside
        ``allowed_languages``. Policy scores always come from the full unmasked
        distribution so ``allowed_languages`` cannot bypass calibrated thresholds;
        when ``top_k`` is requested alongside ``allowed_languages``, ``top_k`` lists
        the top allowed candidates with their unmasked probabilities. Raises
        ValueError for a text without letters or invalid arguments.
        """
        if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1):
            raise ValueError("top_k must be a positive integer")
        allowed = self.validate_allowed_languages(allowed_languages) if allowed_languages is not None else None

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
        ranked = sorted(
            ((self.languages[i], float(probabilities[i])) for i in range(len(self.languages))),
            key=lambda item: (-item[1], item[0]),
        )
        best, confidence = ranked[0]
        margin = float(confidence - ranked[1][1]) if len(ranked) >= 2 else confidence
        if top_k is not None:
            pool = [item for item in ranked if item[0] in allowed] if allowed is not None else ranked
            top_k_entries: tuple[tuple[str, float], ...] | None = tuple(pool[:top_k])
        else:
            top_k_entries = None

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
            ("language_not_allowed", allowed is not None and best not in allowed),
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
            top_k=top_k_entries,
        )

    def predict_details(
        self,
        text: str,
        *,
        allowed_languages: Iterable[str] | None = None,
        top_k: int | None = None,
    ) -> dict:
        """Return calibrated score details and abstain when evidence is insufficient."""
        return self.decide(text, allowed_languages=allowed_languages, top_k=top_k).details

    def predict_guarded_ticket(
        self, title: str, description: str = "", *, cutoff: float = 0.65
    ) -> str:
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

    def predict_ticket(
        self, title: str, description: str = "", *, allow_uncertain: bool = False
    ) -> str:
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


def _cli_details(
    detector: LanguageDetector,
    text: str,
    *,
    allowed_languages: frozenset[str] | None,
    top_k: int | None,
) -> dict:
    try:
        return detector.predict_details(text, allowed_languages=allowed_languages, top_k=top_k)
    except NoLettersError:
        return Decision.letterless(text, bool(detector.calibration)).details


def _cli_plain_predict(
    detector: LanguageDetector,
    text: str,
    *,
    allow_uncertain: bool,
    allowed_languages: frozenset[str] | None,
    ticket_mode: bool,
) -> str:
    if allowed_languages is not None:
        return _cli_details(detector, text, allowed_languages=allowed_languages, top_k=None)["language"]
    if allow_uncertain:
        if ticket_mode:
            return detector.predict_ticket(text, allow_uncertain=True)
        return _cli_details(detector, text, allowed_languages=None, top_k=None)["language"]
    try:
        return detector.predict(text)
    except NoLettersError:
        return "und"


def _iter_cli_lines(text_arg: str | None, input_path: str | None) -> Iterable[str]:
    if input_path is not None:
        if input_path == "-":
            yield from (line.rstrip("\r\n") for line in sys.stdin)
        else:
            with Path(input_path).open(encoding="utf-8") as stream:
                for line in stream:
                    yield line.rstrip("\r\n")
        return
    if text_arg == "-":
        yield from (line.rstrip("\r\n") for line in sys.stdin)
        return
    if text_arg is not None:
        yield text_arg


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--data", type=Path, default=Path("data/demo.csv"))
    training.add_argument("--model", type=Path, default=Path("model.pt"))
    training.add_argument("--epochs", type=int, default=120)
    prediction = commands.add_parser("predict")
    prediction.add_argument("text", nargs="?", default=None, help="Input text, or '-' to read lines from stdin")
    prediction.add_argument("--input", dest="input_path", default=None, help="Read lines from a file or '-' for stdin")
    prediction.add_argument("--model", type=Path, default=None, help="Checkpoint path (defaults to bundled model.npz)")
    prediction.add_argument(
        "--allow-uncertain",
        action="store_true",
        help="Return und when the calibrated acceptance policy rejects the input",
    )
    prediction.add_argument(
        "--json",
        action="store_true",
        help="Emit calibrated predict_details JSON (includes acceptance policy and und_reason)",
    )
    prediction.add_argument(
        "--jsonl",
        action="store_true",
        help="Stream one calibrated predict_details JSON object per input line",
    )
    prediction.add_argument("--top-k", type=int, default=None, help="Include top-k candidates in JSON output")
    prediction.add_argument(
        "--allowed-languages",
        default=None,
        help="Comma-separated allowlist of language codes (e.g. en,pl,de)",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            if args.epochs < 1:
                raise ValueError("The number of epochs must be positive.")
            from torch_models import train

            train(args.data, args.model, args.epochs)
            return

        if args.text is None and args.input_path is None:
            raise ValueError("Provide text, '-', or --input PATH.")
        if args.text is not None and args.input_path is not None:
            raise ValueError("Pass either positional text or --input, not both.")
        if args.json and args.jsonl:
            raise ValueError("Pass at most one of --json and --jsonl.")
        streaming = args.jsonl or args.input_path is not None or args.text == "-"
        if args.json and streaming:
            raise ValueError("Use --jsonl for streaming JSON output with --input or '-'.")
        if args.top_k is not None:
            if args.top_k < 1:
                raise ValueError("top_k must be a positive integer.")
            if not (args.json or args.jsonl):
                raise ValueError("--top-k requires --json or --jsonl.")
        raw_allowed = (
            [code.strip() for code in args.allowed_languages.split(",") if code.strip()]
            if args.allowed_languages is not None
            else None
        )
        detector = LanguageDetector(args.model)
        allowed = detector.validate_allowed_languages(raw_allowed) if raw_allowed is not None else None
        if streaming:
            for line in _iter_cli_lines(args.text, args.input_path):
                if args.jsonl:
                    details = _cli_details(detector, line, allowed_languages=allowed, top_k=args.top_k)
                    print(json.dumps(details, ensure_ascii=False))
                else:
                    print(
                        _cli_plain_predict(
                            detector,
                            line,
                            allow_uncertain=args.allow_uncertain,
                            allowed_languages=allowed,
                            ticket_mode=False,
                        )
                    )
        elif args.json:
            details = _cli_details(detector, args.text, allowed_languages=allowed, top_k=args.top_k)
            print(json.dumps(details, ensure_ascii=False))
        else:
            print(
                _cli_plain_predict(
                    detector,
                    args.text,
                    allow_uncertain=args.allow_uncertain,
                    allowed_languages=allowed,
                    ticket_mode=True,
                )
            )
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
