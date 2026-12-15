"""Average compatible single-model fp32 checkpoints (model soup / weight averaging).

All inputs must share the same language list, architecture, and feature encoding
config, and be uncompressed float32 single-model checkpoints. Any stored
calibration or acceptance policy is stripped from the averaged checkpoint
because thresholds and temperature must be refitted on the averaged weights.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training_schedule import average_state_dicts  # noqa: E402


def average_checkpoints(checkpoints: Sequence[dict]) -> dict:
    """Return a single uncompressed checkpoint holding the mean weights."""
    from language_detector import model_from_checkpoint

    if len(checkpoints) < 2:
        raise ValueError("Averaging requires at least two checkpoints")
    first = checkpoints[0]
    first_languages = list(first["languages"])
    first_config = dict(first.get("config", {}))
    for index, checkpoint in enumerate(checkpoints):
        if checkpoint.get("ensemble"):
            raise ValueError(f"Checkpoint {index} is an ensemble; average single-model checkpoints only")
        config = dict(checkpoint.get("config", {}))
        storage = config.get("weight_storage", "fp32")
        if storage != "fp32":
            raise ValueError(
                f"Checkpoint {index} uses weight_storage={storage!r}; average fp32 checkpoints before compressing"
            )
        if list(checkpoint["languages"]) != first_languages:
            raise ValueError(f"Checkpoint {index} language list does not match checkpoint 0")
        if config != first_config:
            raise ValueError(f"Checkpoint {index} config does not match checkpoint 0")
    averaged_state = average_state_dicts([checkpoint["state_dict"] for checkpoint in checkpoints])
    result = {
        "state_dict": averaged_state,
        "languages": first_languages,
        "config": first_config,
        "averaging": {
            "count": len(checkpoints),
            "seeds": [checkpoint.get("training", {}).get("seed") for checkpoint in checkpoints],
            "best_epochs": [checkpoint.get("training", {}).get("best_epoch") for checkpoint in checkpoints],
        },
    }
    model_from_checkpoint(result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if len(args.inputs) < 2:
        parser.error("--inputs requires at least two checkpoints")
    output_resolved = args.output.resolve()
    if any(path.resolve() == output_resolved for path in args.inputs):
        parser.error("--output must differ from all --inputs")
    if args.output.exists():
        parser.error(f"{args.output} exists; refusing to overwrite")
    checkpoints = [torch.load(path, map_location="cpu", weights_only=True) for path in args.inputs]
    try:
        averaged = average_checkpoints(checkpoints)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    averaged["averaging"]["inputs"] = [str(path) for path in args.inputs]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    torch.save(averaged, temporary)
    temporary.replace(args.output)
    from language_detector import model_from_checkpoint

    try:
        model_from_checkpoint(torch.load(args.output, map_location="cpu", weights_only=True))
    except (ValueError, RuntimeError) as error:
        args.output.unlink()
        print(f"Error: written checkpoint does not load ({error}); removed {args.output}", file=sys.stderr)
        return 2
    print(f"wrote {args.output}: averaged {len(args.inputs)} checkpoints ({args.output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
