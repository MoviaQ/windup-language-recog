"""Lock the acceptance-policy mirror used by tools/fit_acceptance.py.

fit_acceptance.simulate() re-implements the ``und`` rule of
LanguageDetector.predict_details. If the two drift apart, a fitted release
policy would no longer mean what it was fitted for. This test builds a tiny
calibrated model and checks that the simulation accepts exactly the texts the
detector answers.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import numpy_runtime  # noqa: E402
from language_detector import LanguageDetector, encode_batch, evidence_profile  # noqa: E402

import fit_acceptance  # noqa: E402


def build_tiny_model(path: Path, calibration: dict) -> None:
    rng = np.random.default_rng(7)
    languages = ["aa", "bb", "cc"]
    buckets, dim, hidden = 256, 8, 16
    config = {
        "buckets": buckets,
        "embedding_dim": dim,
        "hidden_dim": hidden,
        "arch": "mlp",
        "ngrams": [1, 2, 3],
        "max_length": 2000,
        "word_features": True,
        "preprocessing": "ticket_v2",
        "word_repeat": 4,
    }
    arrays = {
        "embedding.weight": rng.normal(size=(buckets, dim)).astype(np.float32),
        "hidden.weight": rng.normal(size=(hidden, dim)).astype(np.float32) * 0.3,
        "hidden.bias": np.zeros(hidden, dtype=np.float32),
        "classifier.weight": rng.normal(size=(len(languages), hidden)).astype(np.float32) * 0.3,
        "classifier.bias": np.zeros(len(languages), dtype=np.float32),
    }
    meta = {"languages": languages, "members": [{"config": config}], "calibration": calibration}
    numpy_runtime.save_npz(path, meta, [arrays])


class SimulateMirrorTest(unittest.TestCase):
    def _policy_from_scores(self, detector, texts) -> dict:
        """Thresholds placed at score quantiles so both decisions occur."""
        ids, offsets = encode_batch(texts, **detector.encoding_options)
        logits = detector.model.logits(ids, offsets)
        best, confidence, margin = fit_acceptance.softmax_stats(logits, 1.7)
        groups = {"short": 0, "long": 1}
        length = np.asarray(
            [groups[evidence_profile(text)[0]] for text in texts], dtype=np.int64
        )
        short = length == 0
        return {
            "temperature": 1.7,
            "min_confidence": float(np.quantile(confidence, 0.4)),
            "min_confidence_by_language": {
                str(detector.languages[int(best[0])]): float(np.quantile(confidence, 0.2))
            },
            "min_confidence_by_language_and_length": {
                str(detector.languages[int(best[short][0] if short.any() else best[0])]): {
                    "short": float(np.quantile(confidence[short] if short.any() else confidence, 0.9)),
                },
            },
            "min_margin_by_length": {
                "long": float(np.quantile(margin[~short] if (~short).any() else margin, 0.6)),
            },
        }

    def test_simulate_matches_predict_details(self):
        rng = np.random.default_rng(3)
        alphabet = "abcdefghij"
        short = [
            "".join(rng.choice(list(alphabet), size=int(rng.integers(1, 6))))
            for _ in range(100)
        ]
        # Long texts (> three words) exercise the per-length margin floor,
        # which a single-word fixture never reaches.
        long_texts = [
            " ".join(
                "".join(rng.choice(list(alphabet), size=int(rng.integers(2, 9))))
                for _ in range(6)
            )
            for _ in range(100)
        ]
        texts = short + long_texts
        with __import__("tempfile").TemporaryDirectory() as directory:
            # First pass: a placeholder policy just to read the model's scores.
            placeholder = Path(directory) / "placeholder.npz"
            build_tiny_model(placeholder, {"temperature": 1.7})
            scores_detector = LanguageDetector(placeholder)
            policy = self._policy_from_scores(scores_detector, texts)
            path = Path(directory) / "tiny.npz"
            build_tiny_model(path, policy)
            detector = LanguageDetector(path)
            ids, offsets = encode_batch(texts, **detector.encoding_options)
            logits = detector.model.logits(ids, offsets)
            best, confidence, margin = fit_acceptance.softmax_stats(
                logits, detector.calibration["temperature"]
            )
            groups = {"short": 0, "long": 1}
            length = np.asarray(
                [groups[evidence_profile(text)[0]] for text in texts], dtype=np.int64
            )
            arrays = fit_acceptance.Arrays(
                best=best,
                confidence=confidence,
                margin=margin,
                length=length,
                correct=np.ones(len(texts), dtype=bool),
                weight=np.ones(len(texts), dtype=np.float64),
            )
            accepted = fit_acceptance.simulate(
                detector.calibration, detector.languages, arrays
            )
            # A mirror test where everything is accepted proves nothing.
            self.assertTrue(0 < int(accepted.sum()) < len(accepted), "policy decides nothing")
            mismatches = []
            for index, text in enumerate(texts):
                details = detector.predict_details(text)
                detector_accepts = details["language"] != "und"
                if detector_accepts != bool(accepted[index]):
                    mismatches.append((text, details, float(confidence[index]), float(margin[index])))
            self.assertEqual(mismatches, [], f"{len(mismatches)} disagreements")

    def test_policy_is_read_from_the_saved_file(self):
        with __import__("tempfile").TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.npz"
            build_tiny_model(path, {"temperature": 1.7, "min_margin_by_length": {"long": 0.05}})
            detector = LanguageDetector(path)
            self.assertEqual(detector.calibration["temperature"], 1.7)
            self.assertTrue(detector.calibration["min_margin_by_length"])


if __name__ == "__main__":
    unittest.main()
