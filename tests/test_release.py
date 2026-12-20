"""Bundled release model (model.npz, v23): contents and smoke behaviour."""

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from language_detector import DEFAULT_MODEL, LanguageDetector

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "model.npz"


class ReleaseModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not MODEL.exists():
            raise unittest.SkipTest("model.npz is absent; download the complete repository")
        cls.detector = LanguageDetector(MODEL)

    def test_default_path_and_contents(self):
        self.assertEqual(DEFAULT_MODEL, Path("model.npz"))
        self.assertEqual(len(self.detector.languages), 100)
        self.assertEqual(self.detector.model.embedding.weight.dtype, np.int8)
        self.assertEqual(self.detector.model.embedding.shape, (131072, 64))
        # Single network: the policy keys predict_details reads, nothing copied blindly.
        # v23 uses a global cutoff plus a per-length margin floor; the en override
        # (2026-12-14) adds a per-language cutoff and margin floor.
        self.assertEqual(
            sorted(self.detector.calibration),
            [
                "min_confidence",
                "min_confidence_by_language",
                "min_margin_by_language",
                "min_margin_by_length",
                "per_language_rule",
                "rule",
                "temperature",
            ],
        )

    def test_per_language_override_accepts_obvious_english(self):
        """Obvious English must not be refused, including typographic apostrophes."""
        d = self.detector
        for text in (
            "I won't to know if this works",
            "I won\u2019t to know if this works",
            "The quick brown fox jumps over the lazy dog.",
            "I can't log in to my account.",
        ):
            self.assertEqual(d.predict_details(text)["language"], "en", text)

    def test_obvious_text_in_tuned_languages_is_accepted(self):
        """The 50 tuned languages answer clear text instead of refusing it."""
        d = self.detector
        for text, expected in (
            ("Bonjour", "fr"),
            ("No puedo acceder a mi cuenta después de cambiar la contraseña.", "es"),
            ("Non riesco ad accedere al mio account.", "it"),
            ("Ich kann mich nicht anmelden.", "de"),
            ("Je ne peux pas me connecter à mon compte.", "fr"),
        ):
            self.assertEqual(d.predict_details(text)["language"], expected, text)

    def test_confusable_and_untuned_languages_stay_strict(self):
        """bs/hr keep the global policy, and two-word fragments stay refused."""
        d = self.detector
        for language in ("bs", "hr", "pt", "zh", "hi", "id", "ms", "da", "sv", "sk"):
            self.assertNotIn(language, d.calibration["min_margin_by_language"], language)
        self.assertEqual(d.predict_details("a")["language"], "und")
        self.assertEqual(d.predict_details("Ne mogu se prijaviti na svoj račun.")["language"], "und")

    def test_clear_requests_are_accepted(self):
        d = self.detector
        self.assertEqual(d.predict_details("Proszę o pomoc z dostępem do konta.")["language"], "pl")
        self.assertEqual(d.predict_details("Ich kann mich nicht mehr anmelden.")["language"], "de")
        self.assertEqual(
            d.predict_ticket("My VPN stopped working today. Please reinstall it.", allow_uncertain=True), "en"
        )
        self.assertEqual(d.predict_ticket("123", "!!!", allow_uncertain=True), "und")

    def test_guarded_ticket_clear_cases(self):
        d = self.detector
        self.assertEqual(d.predict_guarded_ticket("Konto", "Proszę o pomoc z dostępem do konta."), "pl")
        self.assertEqual(d.predict_guarded_ticket("Konto", "Ich kann mich nicht mehr anmelden."), "de")
        self.assertEqual(d.predict_guarded_ticket("123", "!!!"), "und")

    def test_bokmal_is_answered(self):
        # Owner decision for v22: Bokmål is answered; Nynorsk (not a label) may be answered as nb.
        self.assertEqual(
            self.detector.predict_details("Jeg trenger hjelp med kontoen min, jeg får ikke logget inn.")["language"],
            "nb",
        )

    def test_runs_without_pytorch(self):
        script = (
            "import sys; sys.modules['torch'] = None\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from language_detector import LanguageDetector\n"
            f"print(LanguageDetector({str(MODEL)!r}).predict('Ich kann mich nicht mehr anmelden.'))\n"
        )
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "de")


if __name__ == "__main__":
    unittest.main()
