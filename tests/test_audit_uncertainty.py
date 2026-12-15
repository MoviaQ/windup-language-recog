"""Tests for tools/audit_uncertainty.py (AUGRC, AURC, NAURC, OOD metrics)."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.audit_uncertainty import (
    SCORE_NAMES,
    compute_score_matrix,
    main as audit_main,
    ood_metrics,
    selective_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "model.npz"


class SelectiveMetricsTests(unittest.TestCase):
    def test_perfect_and_constant_rankers_match_closed_form(self):
        # 8 correct (score 2.0), 2 wrong (score 1.0): accuracy a = 0.8
        scores = np.array([2.0] * 8 + [1.0] * 2)
        correct = np.array([1] * 8 + [0] * 2)
        perfect = selective_metrics(scores, correct)
        self.assertAlmostEqual(perfect["accuracy"], 0.8)
        self.assertAlmostEqual(perfect["auroc_f"], 1.0)
        # Closed form for perfect ranker: AUGRC = 0.5 * (1 - a)^2 = 0.02
        self.assertAlmostEqual(perfect["augrc"], 0.5 * 0.2 * 0.2, places=8)
        self.assertAlmostEqual(perfect["naurc"], 0.0, places=8)

        # Constant ranker: AUGRC = 0.5 * (1 - a) = 0.10, AUROC_f = 0.5, NAURC = 1.0
        const = selective_metrics(np.ones(10), correct)
        self.assertAlmostEqual(const["auroc_f"], 0.5)
        self.assertAlmostEqual(const["augrc"], 0.5 * 0.2, places=8)
        self.assertAlmostEqual(const["naurc"], 1.0, places=8)

    def test_tie_handling_is_order_invariant(self):
        scores = np.array([0.9, 0.9, 0.9, 0.5, 0.5, 0.2])
        correct = np.array([1, 0, 1, 0, 1, 0])
        first = selective_metrics(scores, correct)
        perm = np.array([2, 0, 1, 4, 3, 5])
        second = selective_metrics(scores[perm], correct[perm])
        self.assertAlmostEqual(first["augrc"], second["augrc"], places=12)
        self.assertAlmostEqual(first["aurc"], second["aurc"], places=12)
        self.assertAlmostEqual(first["auroc_f"], second["auroc_f"], places=12)

    def test_augrc_identity_holds_for_arbitrary_scores(self):
        rng = np.random.default_rng(0)
        scores = rng.normal(size=200)
        correct = (scores + rng.normal(scale=0.7, size=200) > -0.3).astype(np.int64)
        res = selective_metrics(scores, correct)
        a = res["accuracy"]
        expected_augrc = (1.0 - res["auroc_f"]) * a * (1.0 - a) + 0.5 * (1.0 - a) ** 2
        self.assertAlmostEqual(res["augrc"], expected_augrc, places=10)

    def test_ood_metrics_perfect_and_tied_separation(self):
        perfect = ood_metrics(np.array([5.0, 4.0, 3.0]), np.array([1.0, 0.0, -1.0]))
        self.assertAlmostEqual(perfect["auroc"], 1.0)
        self.assertAlmostEqual(perfect["aupr_ood"], 1.0)
        self.assertAlmostEqual(perfect["fpr_at_95tpr"], 0.0)
        self.assertAlmostEqual(perfect["tpr_at_1fpr"], 1.0)

        tied = ood_metrics(np.ones(4), np.ones(4))
        self.assertAlmostEqual(tied["auroc"], 0.5)
        self.assertAlmostEqual(tied["ood_prevalence"], 0.5)

    def test_compute_score_matrix_shapes_and_invariance(self):
        logits = np.array([[5.0, 2.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float64)
        s1 = compute_score_matrix(logits, temperature=1.0)
        s2 = compute_score_matrix(logits, temperature=2.0)
        self.assertEqual(set(s1.keys()), set(SCORE_NAMES))
        # rlog and energy are temperature-invariant.
        self.assertTrue(np.allclose(s1["rlog"], s2["rlog"]))
        self.assertTrue(np.allclose(s1["energy"], s2["energy"]))
        self.assertAlmostEqual(s1["rlog"][0], 3.0)
        self.assertAlmostEqual(s1["rlog"][1], 0.0)

    def test_cli_runs_torch_free_on_bundled_model(self):
        if not MODEL.exists():
            self.skipTest("model.npz not present")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            eval_csv = root / "eval.csv"
            ood_txt = root / "ood.txt"
            out_json = root / "report.json"
            with eval_csv.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["text", "language"])
                writer.writerows(
                    [
                        ("Please help me reset my password today.", "en"),
                        ("Proszę o pomoc z dostępem do konta.", "pl"),
                        ("Ich kann mich nicht mehr anmelden.", "de"),
                        ("Je ne peux pas me connecter.", "fr"),
                        ("hello", "en"),
                        ("12345 !!!", "en"),
                    ]
                )
            ood_txt.write_text("SELECT * FROM users WHERE id = 1;\nfoo_bar_baz qux\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                code = audit_main(
                    [
                        "--model",
                        str(MODEL),
                        "--csv",
                        str(eval_csv),
                        "--ood",
                        f"code={ood_txt}",
                        "--output",
                        str(out_json),
                    ]
                )
            self.assertEqual(code, 0)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(report["skipped_letterless"], 1)
            self.assertEqual(report["overall"]["msp"]["samples"], 5)
            self.assertIn("code", report["ood"])
            self.assertEqual(set(report["ood"]["code"].keys()), set(SCORE_NAMES))


if __name__ == "__main__":
    unittest.main()
