"""Run LanguageDetector.decide over many texts, optionally in worker processes.

Shared by the evaluation tools. A text with no letter after cleanup
(NoLettersError) comes back as None; any other error propagates.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from language_detector import Decision, LanguageDetector, NoLettersError  # noqa: E402

_DETECTOR: LanguageDetector | None = None


def _init(model_path: str) -> None:
    global _DETECTOR
    _DETECTOR = LanguageDetector(model_path)


def _decide(text: str) -> Decision | None:
    try:
        return _DETECTOR.decide(text)
    except NoLettersError:
        return None


def decide_many(model_path: Path, texts: list[str], workers: int = 1) -> list[Decision | None]:
    """One decision per text, in input order; None for a letterless text."""
    if workers <= 1:
        _init(str(model_path))
        return [_decide(text) for text in texts]
    import multiprocessing

    with multiprocessing.get_context("spawn").Pool(workers, initializer=_init, initargs=(str(model_path),)) as pool:
        return pool.map(_decide, texts, chunksize=512)
