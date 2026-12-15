"""Tests for tools/average_checkpoints.py (cross-seed model soup)."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None
else:
    from language_detector import LanguageDetector, build_model, compress_state_dict
    from tools.average_checkpoints import average_checkpoints, main as average_main


def _make_checkpoint(
    *,
    fill: float,
    seed: int = 42,
    languages: list[str] | None = None,
    buckets: int = 64,
    embedding_dim: int = 8,
    arch: str = "mlp",
    calibration: dict | None = None,
) -> dict:
    languages = languages or ["de", "en", "pl"]
    model = build_model(len(languages), buckets=buckets, embedding_dim=embedding_dim, hidden_dim=16, arch=arch)
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(fill)
    checkpoint = {
        "state_dict": model.state_dict(),
        "languages": languages,
        "config": {
            "buckets": buckets,
            "embedding_dim": embedding_dim,
            "hidden_dim": 16,
            "arch": arch,
            "ngrams": [1, 2, 3],
            "max_length": 2000,
            "word_features": True,
            "preprocessing": "ticket_v2",
        },
        "training": {"seed": seed, "best_epoch": 3},
    }
    if calibration is not None:
        checkpoint["calibration"] = calibration
    return checkpoint


@unittest.skipIf(torch is None, "checkpoint averaging tests require PyTorch")
class AverageCheckpointsTests(unittest.TestCase):
    def test_averages_weights_and_strips_calibration(self):
        first = _make_checkpoint(fill=1.0, seed=42, calibration={"temperature": 1.2, "min_confidence": 0.9})
        second = _make_checkpoint(fill=3.0, seed=43, calibration={"temperature": 1.1, "min_confidence": 0.85})
        averaged = average_checkpoints([first, second])
        self.assertNotIn("calibration", averaged)
        self.assertEqual(averaged["averaging"]["count"], 2)
        self.assertEqual(averaged["averaging"]["seeds"], [42, 43])
        for tensor in averaged["state_dict"].values():
            self.assertTrue(torch.allclose(tensor, torch.full_like(tensor, 2.0)))

    def test_refuses_incompatible_and_malformed_checkpoints(self):
        base = _make_checkpoint(fill=1.0)
        with self.assertRaises(ValueError):
            average_checkpoints([base])
        with self.assertRaises(ValueError):
            average_checkpoints([base, {"config": base["config"]}])
        with self.assertRaises(ValueError):
            average_checkpoints([base, _make_checkpoint(fill=2.0, languages=["en", "de", "pl"])])
        with self.assertRaises(ValueError):
            average_checkpoints([base, _make_checkpoint(fill=2.0, buckets=128)])
        with self.assertRaises(ValueError):
            ensemble = dict(base, ensemble={"companions": [base], "weights": [1, 1], "temperatures": [1, 1]})
            average_checkpoints([base, ensemble])
        compressed = _make_checkpoint(fill=2.0)
        compressed["config"]["weight_storage"] = "int8_rowwise"
        compressed["state_dict"] = compress_state_dict(compressed["state_dict"], "int8_rowwise")
        with self.assertRaises(ValueError):
            average_checkpoints([base, compressed])

    def test_cli_writes_loadable_checkpoint_and_handles_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "seed42.pt"
            second = root / "seed43.pt"
            bad = root / "bad.pt"
            out = root / "soup.pt"
            torch.save(_make_checkpoint(fill=1.0, seed=42), first)
            torch.save(_make_checkpoint(fill=5.0, seed=43), second)
            torch.save({"config": {}}, bad)
            with contextlib.redirect_stdout(io.StringIO()):
                code = average_main(["--inputs", str(first), str(second), "--output", str(out)])
            self.assertEqual(code, 0)
            loaded = torch.load(out, map_location="cpu", weights_only=True)
            self.assertEqual(loaded["averaging"]["inputs"], [str(first), str(second)])
            self.assertTrue(torch.allclose(loaded["state_dict"]["embedding.weight"], torch.full((64, 8), 3.0)))
            detector = LanguageDetector(out)
            self.assertIn(detector.predict("Hello world"), {"de", "en", "pl"})
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                average_main(["--inputs", str(first), str(second), "--output", str(out)])
            self.assertEqual(ctx.exception.code, 2)
            with contextlib.redirect_stderr(io.StringIO()):
                bad_code = average_main(["--inputs", str(first), str(bad), "--output", str(root / "bad_out.pt")])
            self.assertEqual(bad_code, 2)
            self.assertFalse((root / "bad_out.pt").exists())


if __name__ == "__main__":
    unittest.main()
