"""Torch-free API, CLI and packaging tests for v24 Stage 5 (V24.5)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import language_detector
from language_detector import LanguageDetector, NoLettersError

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "model.npz"


@unittest.skipUnless(MODEL.exists(), "model.npz is absent")
class Stage5ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = LanguageDetector(MODEL)

    def test_und_reason_and_reasons_exposed_in_predict_details(self):
        accepted = self.detector.predict_details("Proszę o pomoc z dostępem do konta.")
        self.assertEqual(accepted["language"], "pl")
        self.assertIsNone(accepted["und_reason"])
        self.assertEqual(accepted["reasons"], [])

        refused = self.detector.predict_details("a")
        self.assertEqual(refused["language"], "und")
        self.assertTrue(refused["uncertain"])
        self.assertIsNotNone(refused["und_reason"])
        self.assertIn(refused["und_reason"], refused["reasons"])

    def test_predict_many_preserves_length_caches_und_and_keeps_predict_strict(self):
        detector = LanguageDetector(MODEL)
        inputs = [
            "Proszę o pomoc z dostępem do konta.",
            "",
            "12345 !!!",
            "Ich kann mich nicht mehr anmelden.",
            "   ",
            "Proszę o pomoc z dostępem do konta.",
        ]
        outputs = detector.predict_many(inputs, batch_size=2)
        self.assertEqual(len(outputs), len(inputs))
        self.assertEqual(outputs, ["pl", "und", "und", "de", "und", "pl"])
        # Repeated batch call hits the cache for both normal and letterless rows.
        self.assertEqual(detector.predict_many(inputs, batch_size=2), outputs)
        # Single-item predict() still raises NoLettersError even after predict_many cached "und".
        with self.assertRaises(NoLettersError):
            detector.predict("")
        with self.assertRaises(TypeError):
            detector.predict_many(["hello", None])  # type: ignore[list-item]

    def test_top_k_sorted_and_bounded_to_one(self):
        details = self.detector.predict_details("Proszę o pomoc z dostępem do konta.", top_k=3)
        self.assertIn("top_k", details)
        top_k = details["top_k"]
        self.assertEqual(len(top_k), 3)
        self.assertEqual(top_k[0]["language"], "pl")
        probs = [item["confidence"] for item in top_k]
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertLessEqual(sum(probs), 1.0 + 1e-6)
        with self.assertRaises(ValueError):
            self.detector.predict_details("Hello", top_k=0)
        with self.assertRaises(ValueError):
            self.detector.predict_details("Hello", top_k=True)  # type: ignore[arg-type]

    def test_allowed_languages_never_bypasses_calibrated_policy(self):
        # Regression: restricting to a single language must not renormalize confidence to 1.0
        # and accept an ambiguous input that fails the calibrated policy unmasked.
        raw_ok = self.detector.predict_details("ok")
        self.assertEqual(raw_ok["language"], "und")
        allowed_ok = self.detector.predict_details("ok", allowed_languages=["en"], top_k=1)
        self.assertEqual(allowed_ok["language"], "und")
        self.assertAlmostEqual(allowed_ok["confidence"], raw_ok["confidence"], places=6)
        self.assertAlmostEqual(allowed_ok["margin"], raw_ok["margin"], places=6)
        self.assertIn("low_confidence", allowed_ok["reasons"])
        self.assertEqual(len(allowed_ok["top_k"]), 1)
        self.assertEqual(allowed_ok["top_k"][0]["language"], "en")
        self.assertLess(allowed_ok["top_k"][0]["confidence"], 0.5)

        allowed = ["en", "pl"]
        pl = self.detector.predict_details(
            "Proszę o pomoc z dostępem do konta.",
            allowed_languages=allowed,
            top_k=2,
        )
        self.assertEqual(pl["language"], "pl")
        self.assertEqual({item["language"] for item in pl["top_k"]}, {"en", "pl"})
        self.assertLessEqual(sum(item["confidence"] for item in pl["top_k"]), 1.0 + 1e-6)

        foreign = self.detector.predict_details(
            "アカウントにログインできません。助けてください。",
            allowed_languages=allowed,
            top_k=2,
        )
        self.assertEqual(foreign["language"], "und")
        self.assertEqual(foreign["best_language"], "ja")
        self.assertEqual(foreign["und_reason"], "language_not_allowed")
        self.assertIn("language_not_allowed", foreign["reasons"])
        self.assertEqual({item["language"] for item in foreign["top_k"]}, {"en", "pl"})

        for bad in ([], ["xx"], "en"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.detector.predict_details("Hello", allowed_languages=bad)

    def test_cache_keys_do_not_store_raw_text(self):
        detector = LanguageDetector(MODEL)
        secret = "Super secret ticket body about login"
        detector.predict(secret)
        self.assertTrue(all(isinstance(key, bytes) for key in detector._cache))
        self.assertNotIn(secret, detector._cache)

    def test_resolve_default_model_and_explicit_missing_path(self):
        with tempfile.TemporaryDirectory() as directory:
            empty_cwd = Path(directory) / "cwd"
            empty_cwd.mkdir()
            fake_prefix = Path(directory) / "prefix"
            installed_dir = fake_prefix / "share" / "windup-language-recog"
            installed_dir.mkdir(parents=True)
            installed_model = installed_dir / "model.npz"
            installed_model.write_bytes(b"placeholder")
            old_cwd = Path.cwd()
            try:
                os.chdir(empty_cwd)
                # Explicit relative path must NOT fall back to bundled weights.
                with self.assertRaises(FileNotFoundError):
                    LanguageDetector("model.npz")
                # Default lookup falls back to installed data prefix when adjacent is absent.
                with (
                    mock.patch.object(language_detector, "__file__", str(empty_cwd / "language_detector.py")),
                    mock.patch.object(sys, "prefix", str(fake_prefix)),
                ):
                    self.assertEqual(language_detector.resolve_default_model(), installed_model)
            finally:
                os.chdir(old_cwd)

    def test_cli_json_jsonl_validation_and_letterless_consistency(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            language_detector.main(
                [
                    "predict",
                    "Proszę o pomoc z dostępem do konta.",
                    "--model",
                    str(MODEL),
                    "--json",
                    "--top-k",
                    "2",
                ]
            )
        single = json.loads(buf.getvalue())
        self.assertEqual(single["language"], "pl")
        self.assertEqual(len(single["top_k"]), 2)
        self.assertIsNone(single["und_reason"])

        # Plain CLI letterless input matches JSON/streaming: prints 'und' and exits 0.
        plain_empty = io.StringIO()
        with contextlib.redirect_stdout(plain_empty):
            language_detector.main(["predict", "", "--model", str(MODEL)])
        self.assertEqual(plain_empty.getvalue().strip(), "und")

        stdin_data = "Proszę o pomoc z dostępem do konta.\n\n12345\nIch kann mich nicht mehr anmelden.\n"
        out = io.StringIO()
        with mock.patch("sys.stdin", io.StringIO(stdin_data)), contextlib.redirect_stdout(out):
            language_detector.main(
                [
                    "predict",
                    "-",
                    "--model",
                    str(MODEL),
                    "--jsonl",
                    "--allowed-languages",
                    "pl,de",
                ]
            )
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["language"], "pl")
        self.assertEqual((rows[1]["language"], rows[1]["und_reason"]), ("und", "empty_text"))
        self.assertEqual((rows[2]["language"], rows[2]["und_reason"]), ("und", "no_letters"))
        self.assertEqual(rows[3]["language"], "de")

        with tempfile.TemporaryDirectory() as directory:
            in_file = Path(directory) / "lines.txt"
            in_file.write_text("Proszę o pomoc z dostępem do konta.\n", encoding="utf-8")
            file_out = io.StringIO()
            with contextlib.redirect_stdout(file_out):
                language_detector.main(["predict", "--input", str(in_file), "--model", str(MODEL), "--jsonl"])
            self.assertEqual(json.loads(file_out.getvalue())["language"], "pl")

        # Up-front CLI validation rejects bad flag combinations even on empty stdin.
        bad_argvs = [
            ["predict", "-", "--model", str(MODEL), "--jsonl", "--top-k", "0"],
            ["predict", "Hello", "--model", str(MODEL), "--top-k", "2"],
            ["predict", "-", "--model", str(MODEL), "--json"],
        ]
        for argv in bad_argvs:
            with (
                self.subTest(argv=argv),
                mock.patch("sys.stdin", io.StringIO("")),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as ctx,
            ):
                language_detector.main(argv)
            self.assertEqual(ctx.exception.code, 1)

    def test_evaluate_commonlid_excludes_letterless_after_cleanup(self):
        from tools import evaluate_commonlid

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / "commonlid"
            data_dir.mkdir()
            (data_dir / "sample-commonlid.jsonl").write_text(
                json.dumps({"tag": "pol", "text": "Proszę o pomoc z dostępem do konta."})
                + "\n"
                + json.dumps({"tag": "eng", "text": "https://example.com INC12345"})
                + "\n",
                encoding="utf-8",
            )
            out_path = root / "report.json"
            with contextlib.redirect_stdout(io.StringIO()):
                code = evaluate_commonlid.main(
                    ["--model", str(MODEL), "--data-dir", str(data_dir), "--output", str(out_path)]
                )
            self.assertEqual(code, 0)
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(report["rows_evaluated"], 1)
            self.assertEqual(report["bad_lines_after_cleanup"], 1)
            self.assertNotIn("und", report["per_language"])

    def test_packaging_metadata_and_wheel_install(self):
        pyproject_text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        reqs = [
            line.strip()
            for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        for req in reqs:
            self.assertIn(f'"{req}"', pyproject_text)
        for mod in (
            "language_detector",
            "numpy_runtime",
            "ticket_guard",
            "ticket_patterns",
            "ticket_text",
            "torch_models",
        ):
            self.assertIn(f'"{mod}"', pyproject_text)
            self.assertTrue((ROOT / f"{mod}.py").exists())

        if importlib.util.find_spec("setuptools") is None or importlib.util.find_spec("pip") is None:
            return
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "prefix"
            work_cwd = Path(directory) / "outside"
            work_cwd.mkdir()
            install = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--quiet",
                    "--no-deps",
                    "--no-build-isolation",
                    "--prefix",
                    str(prefix),
                    str(ROOT),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(install.returncode, 0, install.stderr)
            self.assertTrue((prefix / "share" / "windup-language-recog" / "model.npz").exists())
            site_dirs = list(prefix.glob("lib/python*/site-packages")) + list(prefix.glob("Lib/site-packages"))
            self.assertTrue(site_dirs, "installed site-packages directory not found")
            env = {**os.environ, "PYTHONPATH": str(site_dirs[0])}
            probe = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        f"import sys; sys.modules['torch'] = None; sys.prefix = {str(prefix)!r}; "
                        "import language_detector; "
                        "d = language_detector.LanguageDetector(); "
                        "print(d.predict('Proszę o pomoc z dostępem do konta.'))"
                    ),
                ],
                cwd=str(work_cwd),
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(probe.returncode, 0, probe.stderr)
            self.assertEqual(probe.stdout.strip(), "pl")


if __name__ == "__main__":
    unittest.main()
