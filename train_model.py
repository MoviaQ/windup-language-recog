"""Reproducible training with feature caching and validation checkpoint selection."""

import argparse
import csv
import hashlib
import json
import math
import time
from collections import Counter, deque
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from dataset_utils import add_word_rows, read_csv
from language_detector import build_model, encode
from scl_loss import supcon_loss, update_bank
from text_augmentation import SHORT_SPAN_MODES, AugmentationConfig, prepare_training_texts
from training_schedule import (
    DEFAULT_MIN_LR_RATIO,
    LR_SCHEDULES,
    average_state_dicts,
    build_optimizer,
    build_scheduler,
)

ROOT = Path(__file__).resolve().parent


def _encode_ids(job: tuple[str, dict, int]) -> bytes:
    text, config, cap = job
    return np.asarray(
        encode(
            text,
            buckets=config["buckets"],
            ngrams=tuple(config["ngrams"]),
            max_length=cap,
            word_features=config.get("word_features", False),
            preprocessing=config.get("preprocessing", "none"),
            word_repeat=config.get("word_repeat", 4),
        ),
        dtype=np.int32,
    ).tobytes()


def encoding_config(config: dict) -> dict:
    """The config keys that change encode() output (not model size or arch)."""
    return {
        "buckets": config["buckets"],
        "ngrams": list(config["ngrams"]),
        "word_features": config.get("word_features", False),
        "preprocessing": config.get("preprocessing", "none"),
        "word_repeat": config.get("word_repeat", 4),
    }


class _BatchJob(NamedTuple):
    texts: list[str]
    config: dict
    cap: int
    augmentation: AugmentationConfig | None
    eligible: list[bool] | None
    batch_seed: int


def _encode_batch(job: _BatchJob) -> tuple[np.ndarray, np.ndarray]:
    if job.augmentation is not None and job.augmentation.enabled:
        if job.eligible is None:
            raise ValueError("eligible mask is required when streaming augmentation is enabled")
        prepared, remaining_preprocessing = prepare_training_texts(
            job.texts,
            preprocessing=job.config.get("preprocessing", "none"),
            eligible=job.eligible,
            augmentation=job.augmentation,
            seed=job.batch_seed,
        )
        encode_cfg = (
            {**job.config, "preprocessing": remaining_preprocessing}
            if remaining_preprocessing != job.config.get("preprocessing", "none")
            else job.config
        )
    else:
        encode_cfg = job.config
        prepared = job.texts
    pieces = [np.frombuffer(_encode_ids((text, encode_cfg, job.cap)), dtype=np.int32) for text in prepared]
    lengths = np.fromiter((len(piece) for piece in pieces), dtype=np.int64, count=len(pieces))
    offsets = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    return np.concatenate(pieces), offsets


class StreamingDataset:
    """Encode every batch on the fly in worker processes; nothing is cached.

    For corpora whose feature cache would not fit on disk. Encoding is
    deterministic, so a given row order gives the same batches as
    EncodedDataset when augmentation is disabled.
    """

    def __init__(
        self,
        files: list[Path],
        languages: list[str],
        config: dict,
        cap: int,
        workers: int,
        word_row_share: float = 0.0,
        word_row_min_chars: int = 3,
        word_row_seed: int = 42,
        word_row_min_dominance: float = 0.0,
        word_row_max_freq: int = 0,
        augmentation: AugmentationConfig | None = None,
        augmentation_seed: int | None = None,
    ):
        lookup = {language: index for index, language in enumerate(languages)}
        self.texts: list[str] = []
        targets: list[int] = []
        unknown: Counter = Counter()
        for file in files:
            with file.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                for row in reader:
                    index = lookup.get(row["language"])
                    if index is None:
                        unknown[row["language"]] += 1
                        continue
                    self.texts.append(row["text"])
                    targets.append(index)
        if unknown:
            raise ValueError(f"Labels outside the language list: {dict(unknown)}")
        if not self.texts:
            raise ValueError("Dataset is empty.")
        self.base_count = len(targets)
        self.texts, targets = add_word_rows(
            self.texts,
            targets,
            share=word_row_share,
            min_chars=word_row_min_chars,
            seed=word_row_seed,
            preprocessing=config.get("preprocessing", "none"),
            min_dominance=word_row_min_dominance,
            max_freq=word_row_max_freq,
        )
        self.word_rows_added = len(targets) - self.base_count
        self.targets = torch.tensor(targets, dtype=torch.long)
        self.counts = Counter({languages[i]: c for i, c in Counter(targets).items()})
        self.config, self.cap, self.workers = config, cap, workers
        self.augmentation = augmentation
        self.augmentation_seed = word_row_seed if augmentation_seed is None else augmentation_seed

    def __len__(self) -> int:
        return len(self.targets)

    def _make_batch_job(self, indices: torch.Tensor, epoch: int, batch_index: int) -> _BatchJob:
        raw_indices = indices.tolist()
        batch_texts = [self.texts[i] for i in raw_indices]
        if self.augmentation is not None and self.augmentation.enabled:
            eligible = [i < self.base_count for i in raw_indices]
            batch_seed = int.from_bytes(
                hashlib.blake2b(f"{self.augmentation_seed}:{epoch}:{batch_index}".encode(), digest_size=8).digest(),
                "little",
            )
            return _BatchJob(batch_texts, self.config, self.cap, self.augmentation, eligible, batch_seed)
        return _BatchJob(batch_texts, self.config, self.cap, None, None, 0)

    def iter_batches(self, index_batches, prefetch: int | None = None, epoch: int = 0):
        """Yield batches in order, encoding at most `prefetch` ahead.

        Pool.imap is not used: its feeder submits every job at once, so when
        encoding outpaces training the finished batches pile up in memory
        (Exp D on 14.9M rows was OOM-killed at 13 GB).
        """
        import multiprocessing

        prefetch = prefetch or 2 * self.workers
        if prefetch < 1:
            raise ValueError("prefetch must be positive")
        batches = iter(index_batches)
        pending: deque = deque()
        self.max_in_flight = 0
        batch_index = 0
        with multiprocessing.get_context("spawn").Pool(self.workers) as pool:

            def submit() -> None:
                nonlocal batch_index
                indices = next(batches, None)
                if indices is not None:
                    job = self._make_batch_job(indices, epoch, batch_index)
                    batch_index += 1
                    pending.append((indices, pool.apply_async(_encode_batch, (job,))))
                    self.max_in_flight = max(self.max_in_flight, len(pending))

            for _ in range(prefetch):
                submit()
            while pending:
                indices, result = pending.popleft()
                ids, offsets = result.get()
                submit()
                yield indices, (torch.from_numpy(ids.astype(np.int64)), torch.from_numpy(offsets))


class EncodedDataset:
    """Cache features on disk instead of encoding them in every epoch."""

    def __init__(
        self,
        files: list[Path],
        languages: list[str],
        config: dict,
        cap: int,
        workers: int = 1,
        word_row_share: float = 0.0,
        word_row_min_chars: int = 3,
        word_row_seed: int = 42,
        word_row_min_dominance: float = 0.0,
        word_row_max_freq: int = 0,
    ):
        word_row_sig: dict[str, object] = {
            "share": word_row_share,
            "min_chars": word_row_min_chars,
        }
        if word_row_share > 0.0:
            word_row_sig["seed"] = word_row_seed
        if word_row_min_dominance > 0.0:
            word_row_sig["min_dominance"] = word_row_min_dominance
        if word_row_max_freq > 0:
            word_row_sig["max_freq"] = word_row_max_freq
        signature = hashlib.sha256(
            json.dumps(
                {
                    "encoding": encoding_config(config),
                    "cap": cap,
                    "languages": languages,
                    "word_rows": word_row_sig,
                },
                sort_keys=True,
            ).encode()
        )
        rows = []
        for file in files:
            signature.update(file.read_bytes())
            rows.extend(read_csv(file))
        if not rows:
            raise ValueError("Dataset is empty.")
        lookup = {language: index for index, language in enumerate(languages)}
        unknown = Counter(row["language"] for row in rows if row["language"] not in lookup)
        if unknown:
            raise ValueError(f"Labels outside the language list: {dict(unknown)}")
        texts = [row["text"] for row in rows]
        targets = [lookup[row["language"]] for row in rows]
        before = len(targets)
        texts, targets = add_word_rows(
            texts,
            targets,
            share=word_row_share,
            min_chars=word_row_min_chars,
            seed=word_row_seed,
            preprocessing=config.get("preprocessing", "none"),
            min_dominance=word_row_min_dominance,
            max_freq=word_row_max_freq,
        )
        self.word_rows_added = len(targets) - before
        self.targets = torch.tensor(targets, dtype=torch.long)
        self.counts = Counter(languages[target] for target in targets)
        prefix = ROOT / "data" / "cache" / signature.hexdigest()[:24]
        prefix.parent.mkdir(parents=True, exist_ok=True)
        ids_path, offsets_path = prefix.with_suffix(".bin"), prefix.with_suffix(".npy")
        if not ids_path.exists() or not offsets_path.exists():
            temporary = ids_path.with_suffix(".tmp")
            offsets = [0]
            jobs = ((text, config, cap) for text in texts)
            pool = None
            if workers > 1:
                import multiprocessing

                pool = multiprocessing.get_context("spawn").Pool(workers)
                # imap preserves order, so the cache is identical to workers=1.
                encoded = pool.imap(_encode_ids, jobs, chunksize=256)
            else:
                encoded = map(_encode_ids, jobs)
            try:
                with temporary.open("wb") as stream:
                    for index, data in enumerate(encoded):
                        stream.write(data)
                        offsets.append(offsets[-1] + len(data) // 4)
                        if (index + 1) % 100000 == 0:
                            print(f"Encoding: {index + 1}/{len(texts)}", flush=True)
            finally:
                if pool is not None:
                    pool.close()
                    pool.join()
            temporary.replace(ids_path)
            np.save(offsets_path, np.asarray(offsets, dtype=np.int64))
        self.offsets = np.load(offsets_path)
        self.ids = np.memmap(ids_path, mode="r", dtype=np.int32)
        if len(self.offsets) != len(self.targets) + 1 or self.offsets[-1] != len(self.ids):
            raise ValueError(f"Invalid feature cache: {prefix}")

    def __len__(self) -> int:
        return len(self.targets)

    def iter_batches(self, index_batches, epoch: int = 0):
        # Cached features are static; `epoch` matches StreamingDataset's interface.
        for indices in index_batches:
            yield indices, self.batch(indices)

    def batch(self, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        selected = indices.numpy()
        starts, ends = self.offsets[selected], self.offsets[selected + 1]
        offsets = np.concatenate(([0], np.cumsum(ends - starts)[:-1]))
        ids = np.concatenate([self.ids[start:end] for start, end in zip(starts, ends)])
        return torch.from_numpy(ids.astype(np.int64)), torch.from_numpy(offsets)


def _jsonable(value):
    """Arguments for the JSON report: paths (also inside --valid-csv lists) as str."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value


def temperature_row_probabilities(
    targets: torch.Tensor, counts: list[int], alpha: float
) -> torch.Tensor:
    """Per-row draw probabilities giving language L a share proportional to n_L**alpha."""
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("sampling alpha must be finite and in [0, 1]")
    counts_tensor = torch.tensor([float(count) for count in counts], dtype=torch.float64)
    if (counts_tensor == 0).any():
        missing = [index for index, count in enumerate(counts) if count == 0]
        raise ValueError(f"Temperature sampling needs data for every class: {missing}")
    share = counts_tensor**alpha
    share /= share.sum()
    return (share / counts_tensor)[targets].to(torch.float32)


class TemperatureSampler:
    """Two-stage class-then-row sampler supporting >2^24 rows (unlike torch.multinomial)."""

    def __init__(self, targets: torch.Tensor, counts: list[int], alpha: float):
        if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
            raise ValueError("sampling alpha must be finite and in [0, 1]")
        counts_tensor = torch.tensor([float(count) for count in counts], dtype=torch.float64)
        if (counts_tensor == 0).any():
            missing = [index for index, count in enumerate(counts) if count == 0]
            raise ValueError(f"Temperature sampling needs data for every class: {missing}")
        share = counts_tensor**alpha
        self.class_probs = share / share.sum()
        self.by_class = [torch.nonzero(targets == index, as_tuple=False).flatten() for index in range(len(counts))]

    def draw(self, num_samples: int) -> torch.Tensor:
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        drawn_classes = torch.multinomial(self.class_probs, num_samples, replacement=True)
        per_class = torch.bincount(drawn_classes, minlength=len(self.by_class)).tolist()
        parts = [
            rows[torch.randint(len(rows), (count,))]
            for rows, count in zip(self.by_class, per_class)
            if count > 0
        ]
        selected = torch.cat(parts)
        return selected[torch.randperm(num_samples)]


def score(
    model: nn.Module, data: EncodedDataset, batch_size: int, classes: int
) -> dict:
    model.eval()
    confusion = torch.zeros((classes, classes), dtype=torch.long)
    total_loss = 0.0
    with torch.inference_mode():
        for indices in torch.arange(len(data)).split(batch_size):
            logits = model(*data.batch(indices))
            targets = data.targets[indices]
            total_loss += nn.functional.cross_entropy(
                logits, targets, reduction="sum"
            ).item()
            predicted = logits.argmax(dim=1)
            confusion += torch.bincount(
                targets * classes + predicted, minlength=classes * classes
            ).reshape(classes, classes)
    support = confusion.sum(dim=1)
    present = support > 0
    correct = confusion.diag()
    recall = correct.double() / support.clamp(min=1)
    precision = correct.double() / confusion.sum(dim=0).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
    return {
        "samples": len(data),
        "accuracy": correct.sum().item() / len(data),
        "macro_recall": recall[present].mean().item(),
        "macro_f1": f1[present].mean().item(),
        "loss": total_loss / len(data),
        "per_language": {
            str(index): {
                "samples": support[index].item(),
                "recall": recall[index].item(),
                "precision": precision[index].item(),
                "f1": f1[index].item(),
            }
            for index in range(classes)
            if support[index]
        },
        "confusion": confusion.tolist(),
    }


def _snapshot_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}


def _save_checkpoint(
    path: Path,
    state_dict: dict[str, torch.Tensor],
    languages: list[str],
    config: dict,
    training_meta: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "state_dict": state_dict,
            "languages": languages,
            "config": config,
            "training": training_meta,
        },
        temporary,
    )
    temporary.replace(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--buckets", type=int, default=65536)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--arch", choices=("linear", "mlp"), default="linear")
    parser.add_argument("--train-length", type=int, default=384)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=Path, default=ROOT / "model.pt")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/prepared")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--word-features", action="store_true")
    parser.add_argument("--ngram-max", type=int, default=4)
    parser.add_argument(
        "--preprocessing", choices=("none", "ticket_v2"), default="none"
    )
    parser.add_argument(
        "--selection", choices=("macro_f1", "accuracy"), default="macro_f1"
    )
    parser.add_argument("--uniform-loss", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--word-row-share",
        type=float,
        default=0.0,
        help="Append one isolated word for this share of training rows (experiment E1.0). "
        "0 disables. Validation is never augmented.",
    )
    parser.add_argument("--word-row-min-chars", type=int, default=3)
    parser.add_argument(
        "--word-row-min-dominance",
        type=float,
        default=0.0,
        help="Drop isolated-word rows whose share for their row's label is below this "
        "threshold across sampled word rows (e.g. 0.85; 0 disables).",
    )
    parser.add_argument(
        "--word-row-max-freq",
        type=int,
        default=0,
        help="Subsample isolated-word (word, label) pairs above this count down to "
        "an expected count of max-freq (LiteLID style, e.g. 1000; 0 disables).",
    )
    parser.add_argument(
        "--short-span-prob",
        type=float,
        default=0.0,
        help="Per-epoch probability of cropping a streaming training row to a short span "
        "(requires --stream-workers >= 1; 0 disables).",
    )
    parser.add_argument("--short-span-min-chars", type=int, default=5)
    parser.add_argument("--short-span-max-chars", type=int, default=40)
    parser.add_argument("--short-span-mode", choices=SHORT_SPAN_MODES, default="random")
    parser.add_argument(
        "--noise-norm-prob",
        type=float,
        default=0.0,
        help="Per-epoch probability of stripping punctuation and digits on a streaming "
        "training row (requires --stream-workers >= 1; 0 disables).",
    )
    parser.add_argument(
        "--scl-weight",
        type=float,
        default=0.0,
        help="Weight of the supervised-contrastive term (research E1.3). 0 disables.",
    )
    parser.add_argument("--scl-temperature", type=float, default=0.1)
    parser.add_argument(
        "--scl-memory",
        type=int,
        default=2048,
        help="Embeddings kept in the contrastive memory bank.",
    )
    parser.add_argument("--short-only", action="store_true")
    parser.add_argument(
        "--valid-csv",
        type=Path,
        action="append",
        help="Validation CSV(s) for checkpoint selection, replacing the "
        "data-dir valid*.csv files (e.g. FLORES dev from tools/export_flores_csv.py).",
    )
    parser.add_argument(
        "--encode-workers",
        type=int,
        default=1,
        help="Processes for building feature caches; output is identical.",
    )
    parser.add_argument(
        "--stream-workers",
        type=int,
        default=0,
        help="Encode training batches on the fly in N processes instead of "
        "building a disk cache (for corpora whose cache does not fit on disk).",
    )
    parser.add_argument(
        "--sampling-alpha",
        type=float,
        help="Temperature sampling: each epoch draws rows so that language L "
        "has probability proportional to n_L**alpha (0.0 for equal per-language "
        "share, 0.3 as in NLLB/OpenLID). Requires --uniform-loss so classes are "
        "not rebalanced twice.",
    )
    parser.add_argument(
        "--epoch-rows",
        type=int,
        default=None,
        help="Rows drawn per epoch under --sampling-alpha (default: full training set size). "
        "Keeps steps per epoch fixed when extra rows are added to a subset of languages.",
    )
    parser.add_argument(
        "--lr-schedule",
        choices=LR_SCHEDULES,
        default="plateau",
        help="Learning-rate schedule: plateau (ReduceLROnPlateau) or cosine (per-batch cosine decay).",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=float,
        default=0.0,
        help="Linear warmup length in epochs for --lr-schedule cosine.",
    )
    parser.add_argument(
        "--min-lr-ratio",
        type=float,
        default=None,
        help=f"Final LR fraction for --lr-schedule cosine (default {DEFAULT_MIN_LR_RATIO}).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
        help="AdamW weight decay on 2-D+ non-embedding weights (0 keeps Adam).",
    )
    parser.add_argument(
        "--swa-epochs",
        type=int,
        default=0,
        help="Average the last N epoch checkpoints and select the average if it "
        "matches or beats the best single epoch on validation (0 disables).",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite and non-negative.")
    if args.swa_epochs < 0 or args.swa_epochs == 1:
        parser.error("--swa-epochs must be 0 or at least 2.")
    if args.swa_epochs > args.epochs:
        parser.error("--swa-epochs cannot exceed --epochs.")
    if args.lr_schedule == "plateau":
        if args.warmup_epochs != 0.0:
            parser.error("--warmup-epochs requires --lr-schedule cosine.")
        if args.min_lr_ratio is not None:
            parser.error("--min-lr-ratio requires --lr-schedule cosine.")
        min_lr_ratio = DEFAULT_MIN_LR_RATIO
    else:
        if not math.isfinite(args.warmup_epochs) or not 0.0 <= args.warmup_epochs <= args.epochs:
            parser.error("--warmup-epochs must be finite and in [0, --epochs].")
        min_lr_ratio = DEFAULT_MIN_LR_RATIO if args.min_lr_ratio is None else args.min_lr_ratio
        if not math.isfinite(min_lr_ratio) or not 0.0 <= min_lr_ratio <= 1.0:
            parser.error("--min-lr-ratio must be finite and in [0, 1].")
    if not math.isfinite(args.word_row_share) or not 0.0 <= args.word_row_share <= 1.0:
        parser.error("--word-row-share must be finite and in [0, 1].")
    if args.word_row_min_chars < 1:
        parser.error("--word-row-min-chars must be positive.")
    if not math.isfinite(args.word_row_min_dominance) or not 0.0 <= args.word_row_min_dominance <= 1.0:
        parser.error("--word-row-min-dominance must be finite and in [0, 1].")
    if args.word_row_max_freq < 0:
        parser.error("--word-row-max-freq must be non-negative.")
    if args.word_row_share == 0.0 and (args.word_row_min_dominance > 0.0 or args.word_row_max_freq > 0):
        parser.error("--word-row-min-dominance and --word-row-max-freq require --word-row-share > 0.")
    try:
        augmentation = AugmentationConfig(
            short_span_prob=args.short_span_prob,
            short_span_min_chars=args.short_span_min_chars,
            short_span_max_chars=args.short_span_max_chars,
            short_span_mode=args.short_span_mode,
            noise_norm_prob=args.noise_norm_prob,
        )
    except ValueError as error:
        parser.error(str(error))
    if augmentation.enabled and args.stream_workers == 0:
        parser.error("--short-span-prob and --noise-norm-prob require --stream-workers >= 1.")
    if args.scl_weight < 0:
        parser.error("--scl-weight must be non-negative.")
    if args.scl_weight and args.scl_temperature <= 0:
        parser.error("--scl-temperature must be positive.")
    if args.scl_weight and args.scl_memory < 1:
        parser.error("--scl-memory must be positive.")
    if args.sampling_alpha is not None:
        if not math.isfinite(args.sampling_alpha) or not 0.0 <= args.sampling_alpha <= 1.0:
            parser.error("--sampling-alpha must be finite and in [0, 1].")
        if not args.uniform_loss:
            parser.error(
                "--sampling-alpha already rebalances languages; pass --uniform-loss "
                "to disable the inverse-square-root loss weights."
            )
    if args.epoch_rows is not None:
        if args.sampling_alpha is None:
            parser.error("--epoch-rows requires --sampling-alpha.")
        if args.epoch_rows < 1:
            parser.error("--epoch-rows must be positive.")
    if args.encode_workers < 1:
        parser.error("--encode-workers must be positive.")
    if args.stream_workers < 0:
        parser.error("--stream-workers must be zero (cache) or positive.")
    if (
        min(
            args.epochs,
            args.patience,
            args.batch_size,
            args.threads,
            args.buckets,
            args.embedding_dim,
            args.train_length,
        )
        < 1
        or not math.isfinite(args.lr)
        or args.lr <= 0
    ):
        parser.error("Training parameters must be positive.")
    if args.train_length > 384:
        parser.error(
            "--train-length cannot exceed the 384 characters checked for duplicates."
        )
    if not 0 <= args.dropout < 1 or args.ngram_max < 1:
        parser.error("Dropout must be in [0, 1), and --ngram-max must be positive.")
    start = time.perf_counter()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    languages = manifest["languages"]
    config = {
        "buckets": args.buckets,
        "embedding_dim": args.embedding_dim,
        "hidden_dim": args.hidden_dim,
        "arch": args.arch,
        "ngrams": list(range(1, args.ngram_max + 1)),
        "max_length": 2000,
        "word_features": args.word_features,
        "preprocessing": args.preprocessing,
    }
    suffixes = (
        ("_short", "_mixed", "_ascii", "_chat")
        if args.short_only
        else ("", "_short", "_mixed", "_ascii", "_chat")
    )
    train_files = [
        args.data_dir / f"train{suffix}.csv"
        for suffix in suffixes
        if (args.data_dir / f"train{suffix}.csv").exists()
    ]
    valid_files = args.valid_csv or [
        args.data_dir / f"valid{suffix}.csv"
        for suffix in ("", "_short", "_mixed", "_ascii")
        if (args.data_dir / f"valid{suffix}.csv").exists()
    ]
    print(f"Languages: {len(languages)}; preparing feature caches...", flush=True)
    if args.stream_workers:
        training = StreamingDataset(
            train_files,
            languages,
            config,
            args.train_length,
            args.stream_workers,
            word_row_share=args.word_row_share,
            word_row_min_chars=args.word_row_min_chars,
            word_row_seed=args.seed,
            word_row_min_dominance=args.word_row_min_dominance,
            word_row_max_freq=args.word_row_max_freq,
            augmentation=augmentation,
            augmentation_seed=args.seed,
        )
    else:
        training = EncodedDataset(
            train_files,
            languages,
            config,
            args.train_length,
            args.encode_workers,
            word_row_share=args.word_row_share,
            word_row_min_chars=args.word_row_min_chars,
            word_row_seed=args.seed,
            word_row_min_dominance=args.word_row_min_dominance,
            word_row_max_freq=args.word_row_max_freq,
        )
    if training.word_rows_added:
        print(f"Word rows added: {training.word_rows_added}", flush=True)
    validation = EncodedDataset(
        valid_files, languages, config, args.train_length, args.encode_workers
    )
    sampler = None
    if args.sampling_alpha is not None:
        sampler = TemperatureSampler(
            training.targets,
            [training.counts[language] for language in languages],
            args.sampling_alpha,
        )
    epoch_rows = args.epoch_rows if args.epoch_rows is not None else len(training)
    model = build_model(len(languages), args.buckets, args.embedding_dim, args.hidden_dim, args.arch)
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    # Inverse-square-root frequency weights reduce large-language dominance.
    # A declared label with no training rows would make 0 ** -0.5 undefined;
    # weight 1 is harmless because such a label never appears in a batch.
    weights = torch.tensor(
        [max(1, training.counts[language]) ** -0.5 for language in languages]
    )
    weights /= weights.mean()
    criterion = nn.CrossEntropyLoss(weight=None if args.uniform_loss else weights)
    scheduler = build_scheduler(
        optimizer,
        schedule=args.lr_schedule,
        epochs=args.epochs,
        steps_per_epoch=math.ceil(epoch_rows / args.batch_size),
        early_stop_patience=args.patience,
        warmup_epochs=args.warmup_epochs,
        min_lr_ratio=min_lr_ratio,
    )
    best, best_epoch, stale = -1.0, 0, 0
    history = []
    swa_snapshots: deque[tuple[int, dict[str, torch.Tensor]]] | None = (
        deque(maxlen=args.swa_epochs) if args.swa_epochs else None
    )
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_scl = 0.0
        bank_embeddings = bank_labels = None
        if sampler is None:
            order = torch.randperm(len(training))
        else:
            order = sampler.draw(epoch_rows)
        for indices, inputs in training.iter_batches(order.split(args.batch_size), epoch=epoch):
            optimizer.zero_grad(set_to_none=True)
            if args.dropout:
                keep = torch.rand(len(inputs[0])) >= args.dropout
                # Keep at least the first feature of each input.
                keep[inputs[1]] = True
                cumulative = keep.long().cumsum(0)
                inputs = (inputs[0][keep], cumulative[inputs[1]] - 1)
            targets = training.targets[indices]
            if args.scl_weight:
                logits, embeddings = model(*inputs, return_embedding=True)
            else:
                logits = model(*inputs)
            loss = criterion(logits, targets)
            if args.scl_weight:
                contrastive = supcon_loss(
                    embeddings,
                    targets,
                    bank_embeddings=bank_embeddings,
                    bank_labels=bank_labels,
                    temperature=args.scl_temperature,
                )
                loss = loss + args.scl_weight * contrastive
                total_scl += float(contrastive.detach()) * len(indices)
                bank_embeddings, bank_labels = update_bank(
                    bank_embeddings, bank_labels, embeddings, targets, args.scl_memory
                )
            loss.backward()
            optimizer.step()
            scheduler.step_batch()
            total_loss += loss.item() * len(indices)
        metrics = score(model, validation, args.batch_size, len(languages))
        selection_score = metrics[args.selection]
        scheduler.step_epoch(selection_score)
        record = {
            "epoch": epoch,
            "train_loss": total_loss / epoch_rows,
            "valid_accuracy": metrics["accuracy"],
            "valid_macro_f1": metrics["macro_f1"],
            "seconds": time.perf_counter() - epoch_start,
            "lr": scheduler.lr,
        }
        if args.scl_weight:
            record["scl_loss"] = total_scl / epoch_rows
        history.append(record)
        print(json.dumps(record), flush=True)
        if swa_snapshots is not None:
            swa_snapshots.append((epoch, _snapshot_state(model)))
        if selection_score > best + 1e-5:
            best, best_epoch, stale = selection_score, epoch, 0
            selected_meta = {
                "kind": "epoch",
                "epoch": epoch,
                "selection_score": best,
                "valid_macro_f1": metrics["macro_f1"],
            }
            _save_checkpoint(
                args.model,
                _snapshot_state(model),
                languages,
                config,
                {
                    "seed": args.seed,
                    "best_epoch": epoch,
                    "selection_metric": args.selection,
                    "selection_score": best,
                    "validation_macro_f1": metrics["macro_f1"],
                    "selected": selected_meta,
                    "manifest": manifest,
                },
            )
        else:
            stale += 1
            if stale >= args.patience:
                print("Early stopping: validation did not improve.", flush=True)
                break
    best_record = next(record for record in history if record["epoch"] == best_epoch)
    best_single_macro_f1 = best_record["valid_macro_f1"]
    selected = {
        "kind": "epoch",
        "epoch": best_epoch,
        "selection_score": best,
        "valid_macro_f1": best_single_macro_f1,
    }
    swa_summary = None
    if swa_snapshots is not None and len(swa_snapshots) >= 2:
        swa_state = average_state_dicts([state for _, state in swa_snapshots])
        model.load_state_dict(swa_state)
        swa_metrics = score(model, validation, args.batch_size, len(languages))
        swa_score = swa_metrics[args.selection]
        swa_selected = swa_score >= best
        swa_summary = {
            "epochs": [ep for ep, _ in swa_snapshots],
            "valid_accuracy": swa_metrics["accuracy"],
            "valid_macro_f1": swa_metrics["macro_f1"],
            "selection_score": swa_score,
            "selected": swa_selected,
        }
        print(json.dumps({"swa": swa_summary}), flush=True)
        if swa_selected:
            selected = {
                "kind": "swa",
                "epochs": swa_summary["epochs"],
                "selection_score": swa_score,
                "valid_macro_f1": swa_metrics["macro_f1"],
            }
            _save_checkpoint(
                args.model,
                swa_state,
                languages,
                config,
                {
                    "seed": args.seed,
                    "best_single_epoch": best_epoch,
                    "selection_metric": args.selection,
                    "selection_score": swa_score,
                    "validation_macro_f1": swa_metrics["macro_f1"],
                    "selected": selected,
                    "swa": swa_summary,
                    "manifest": manifest,
                },
            )
    report = {
        "config": config,
        "seed": args.seed,
        "training_samples": len(training),
        "validation_samples": len(validation),
        "train_files": [str(path) for path in train_files],
        "valid_files": [str(path) for path in valid_files],
        "best_epoch": best_epoch,
        "best_valid_macro_f1": best_single_macro_f1,
        "seconds": time.perf_counter() - start,
        "history": history,
        "arguments": {key: _jsonable(value) for key, value in vars(args).items()},
    }
    report["selection_metric"] = args.selection
    report["best_selection_score"] = best
    report["selected"] = selected
    if swa_summary is not None:
        report["swa"] = swa_summary
    report_path = args.report_dir / "training.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    selected_label = f"SWA({selected['epochs']})" if selected["kind"] == "swa" else f"epoch {best_epoch}"
    print(f"Selected {selected_label}; saved {args.model}", flush=True)


if __name__ == "__main__":
    main()
