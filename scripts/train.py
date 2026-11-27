"""Fine-tune TrOCR Base Stage1 on IAM train.csv (Phase 2 recipe) and select on validation.csv.

Recipe (docs/IMPROVEMENT_PLAN.md, Phase 2): labels without the leading <s> and
decoding from </s> (``--label-format eos_start``), AdamW with warmup and linear
or cosine decay, label smoothing, mild augmentation, the same preprocessing as
inference, bf16/fp16 autocast, gradient checkpointing, and per-epoch selection
on a fixed validation subset decoded through ``TrOCRInference`` with a named
decoder preset. The test split is never read.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DECODERS,
    DEFAULT_LABEL_FORMAT,
    LABEL_FORMATS,
    TRAINING_PREPROCESSING,
    TRAINING_VALIDATION_DECODER,
    TRAINING_VALIDATION_SUBSET,
)
from src.data.augmentation import LineAugmenter  # noqa: E402
from src.data.mixture import MixedLineDataset, build_components, parse_mix  # noqa: E402
from src.data.photo_augmentation import PhotoAugmenter  # noqa: E402
from src.data.preprocessing import PREPROCESSORS  # noqa: E402
from src.data.split_validation import validate_writer_independent_splits  # noqa: E402
from src.data.trocr_dataset import IAMTrOCRDataset  # noqa: E402
from src.inference.trocr_inference import TrOCRInference  # noqa: E402
from src.metrics import compute_cer_wer  # noqa: E402
from src.model import MODEL_NAME, get_model  # noqa: E402
from src.training.recipe import build_scheduler, collate_batch, smoothed_loss, validation_subset_indices, write_recipe  # noqa: E402

REPEATED_PHRASE = re.compile(r"\b([\w']+)(?:\s+\1){2,}\b", re.IGNORECASE | re.UNICODE)
STATE_FILE = "training_state.pt"
# Arguments that may differ when resuming a run (everything else must match run_config.json).
RESUMABLE_ARGS = {"resume", "stop_after_epoch", "patience", "num_workers", "val_batch_size", "allow_model_download"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=None, help="New run directory (default outputs/checkpoints/stage1_v2_<date>); never overwritten.")
    parser.add_argument("--resume", action="store_true", help="Continue the run in --output-dir from latest_checkpoint.")
    parser.add_argument("--epochs", type=int, default=20, help="Planned epochs; sets the LR schedule, so it cannot change on --resume.")
    parser.add_argument("--stop-after-epoch", type=int, default=None, help="Pause after this epoch (continue later with --resume).")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--schedule", choices=("linear", "cosine"), default="linear")
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--label-format", choices=tuple(LABEL_FORMATS), default=DEFAULT_LABEL_FORMAT)
    parser.add_argument("--preprocessing", choices=PREPROCESSORS, default=TRAINING_PREPROCESSING)
    parser.add_argument("--augment-prob", type=float, default=0.5, help="Probability of each augmentation; 0 disables augmentation.")
    parser.add_argument("--margin-prob", type=float, default=None, help="Probability of the random crop-margin augmentation (default: --augment-prob); 0 disables it.")
    parser.add_argument("--photo-aug-prob", type=float, default=0.0, help="Probability of each photo-realistic transform (ruled paper, ink colour, shadow, camera). 0 keeps IAM-like scans.")
    parser.add_argument("--mix", type=str, default=None, help='Training mixture, e.g. "iam=0.4,gnhk=0.34,school=0.06,synthetic=0.2". Default: IAM train only.')
    parser.add_argument("--epoch-lines", type=int, default=None, help="Lines per epoch for --mix (default: all of IAM train at its share).")
    parser.add_argument("--init-checkpoint", type=Path, default=None, help="Continue from this checkpoint directory (e.g. a v3 best_model) instead of the pretrained base model.")
    parser.add_argument("--val-extra-csv", type=Path, default=None, help="A second validation CSV (e.g. school_notebooks val) reported every epoch and used for selection.")
    parser.add_argument("--val-extra-root", type=Path, default=None, help="Root its relative image paths resolve against (default: the CSV's dataset directory).")
    parser.add_argument("--val-extra-subset", type=int, default=200, help="Fixed random lines used from --val-extra-csv.")
    parser.add_argument("--val-cer-limit", type=float, default=None,
                        help="Hard constraint on the main (IAM) validation CER: an epoch above it can never become best_model, "
                             "however good its mixture score. v4 traded 1.3 IAM CER points for real-world accuracy; this is the "
                             "lever that stops that. Until an epoch satisfies it, best_model is the best unconstrained epoch so far "
                             "and its recipe records meets_val_cer_limit=false.")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto", help="auto = bf16 if supported, else fp16 (CUDA), else fp32.")
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    parser.add_argument("--val-decoder", choices=tuple(DECODERS), default=TRAINING_VALIDATION_DECODER)
    parser.add_argument("--val-subset", type=int, default=TRAINING_VALIDATION_SUBSET, help="Fixed random validation lines used every epoch.")
    parser.add_argument("--val-batch-size", type=int, default=4, help="4 is fastest on an 8 GB card; larger batches spill into shared memory.")
    parser.add_argument("--patience", type=int, default=4, help="Stop after this many epochs without a validation CER improvement.")
    parser.add_argument("--min-delta", type=float, default=0.001, help="Minimum CER improvement that resets early stopping.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0, help="Keep 0 on Windows unless worker loading is verified.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Smoke-test cap; never changes CSVs.")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Smoke-test cap on the validation subset.")
    parser.add_argument("--allow-model-download", action="store_true", help="Allow Transformers to download MODEL_NAME if absent from the local cache.")
    return parser.parse_args(argv)


def check_args(args: argparse.Namespace) -> None:
    positive = ("epochs", "batch_size", "gradient_accumulation_steps", "patience", "val_batch_size", "val_subset")
    if any(getattr(args, name) < 1 for name in positive):
        raise ValueError(f"These must be positive: {', '.join(positive)}.")
    if args.learning_rate <= 0 or args.weight_decay < 0 or args.min_delta < 0:
        raise ValueError("learning rate must be positive; weight decay and min-delta nonnegative.")
    if not 0 <= args.warmup_ratio < 1 or not 0 <= args.label_smoothing < 1 or not 0 <= args.augment_prob <= 1:
        raise ValueError("warmup ratio and label smoothing must be in [0, 1); augment-prob in [0, 1].")
    if args.margin_prob is not None and not 0 <= args.margin_prob <= 1:
        raise ValueError("margin-prob must be in [0, 1].")
    if args.val_cer_limit is not None and not 0 < args.val_cer_limit < 1:
        raise ValueError("val-cer-limit is a rate in (0, 1), e.g. 0.034 for 3.4%.")


def pick_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    """Autocast dtype, or None for full fp32."""
    if device.type != "cuda" or precision == "fp32":
        return None
    if precision == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.bfloat16 if precision == "bf16" else torch.float16


def limit_dataset(dataset: Dataset, maximum: int | None) -> Dataset:
    if maximum is None:
        return dataset
    if maximum < 1:
        raise ValueError("Sample caps must be at least 1 when provided.")
    return Subset(dataset, range(min(maximum, len(dataset))))


def dataset_augmenters(dataset: object) -> list[object]:
    """Every augmenter inside a dataset, however it is wrapped (Subset, mixture, component)."""
    found: dict[int, object] = {}
    stack = [dataset]
    while stack:
        item = stack.pop()
        if isinstance(item, Subset):
            stack.append(item.dataset)
            continue
        if isinstance(item, MixedLineDataset):
            stack.extend(item.components.values())
            continue
        for attribute in ("augment", "photo_augment"):
            augmenter = getattr(item, attribute, None)
            if augmenter is not None and hasattr(augmenter, "reseed"):
                found.setdefault(id(augmenter), augmenter)
    return list(found.values())


class WorkerSeeder:
    """Give every dataloader worker its own augmentation stream.

    Workers are separate processes (spawned on Windows), so without this they
    would all draw the same rotations, margins and photo effects. A class, not
    a closure, because the initialiser has to be pickled to each worker.
    """

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def __call__(self, worker_id: int) -> None:
        info = torch.utils.data.get_worker_info()
        for position, augmenter in enumerate(dataset_augmenters(info.dataset if info else None)):
            augmenter.reseed(self.seed + 9973 * (worker_id + 1) + position)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def move_optimizer_state(optimizer: torch.optim.Optimizer, device: torch.device | str) -> None:
    """Move AdamW moments between GPU and CPU. On 8 GB they leave too little room for beam search."""
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def validate(
    model: VisionEncoderDecoderModel,
    processor: TrOCRProcessor,
    dataset: IAMTrOCRDataset,
    indices: list[int],
    args: argparse.Namespace,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    prefix: str = "validation",
) -> tuple[dict[str, float], list[dict[str, str]]]:
    """Teacher-forced loss plus decoded CER/WER on the fixed subset, through the inference code path."""
    model.eval()
    inference = TrOCRInference.from_model(model, processor, preprocessing=args.preprocessing, device=device)
    decoder_options = DECODERS[args.val_decoder]
    total_loss, references, predictions, line_ids = 0.0, [], [], []
    loader = DataLoader(Subset(dataset, indices), batch_size=args.val_batch_size, shuffle=False, collate_fn=collate_batch)
    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation loss", leave=False):
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
                total_loss += model(pixel_values=pixel_values, labels=labels).loss.item() * len(labels)
    for start in tqdm(range(0, len(indices), args.val_batch_size), desc="Validation decode", leave=False):
        chunk = indices[start:start + args.val_batch_size]
        # Full precision, exactly like TrOCRInference in the app and evaluator.
        predictions.extend(inference.predict_images([dataset.load_image(i) for i in chunk], batch_size=args.val_batch_size, **decoder_options))
        references.extend(dataset.text(i) for i in chunk)
        line_ids.extend(str(dataset.data.iloc[i]["line_id"]) for i in chunk)
    cer, wer = compute_cer_wer(references, predictions)
    strict_cer, strict_wer = compute_cer_wer(references, predictions, strict=True)
    metrics = {
        f"{prefix}_loss": total_loss / len(indices),
        f"{prefix}_cer": cer,
        f"{prefix}_wer": wer,
        f"{prefix}_strict_cer": strict_cer,
        f"{prefix}_strict_wer": strict_wer,
        f"{prefix}_empty_rate": sum(not p.strip() for p in predictions) / len(predictions),
        f"{prefix}_repeated_phrase_rate": sum(bool(REPEATED_PHRASE.search(p)) for p in predictions) / len(predictions),
    }
    rows = [{"line_id": i, "reference": r, "prediction": p} for i, r, p in zip(line_ids, references, predictions)]
    model.train()
    return metrics, rows


def selection_decision(
    selection_cer: float,
    meets_limit: bool,
    best_cer: float,
    best_meets_limit: bool,
    min_delta: float,
) -> tuple[bool, bool]:
    """Should this epoch become best_model, and does it reset early stopping?

    Without ``--val-cer-limit`` both flags are always True (``meets_limit`` is
    True everywhere) and this is the plain "lowest selection CER wins" rule.

    With the limit there are three cases:
    - the first epoch to meet it always wins, however high its selection CER:
      a checkpoint that breaks IAM is not a candidate at all;
    - once one has met it, an epoch that does not can never win;
    - epochs on the same side of the limit are compared on selection CER.
    """
    if meets_limit and not best_meets_limit:
        return True, True
    if meets_limit != best_meets_limit:
        return False, False
    return selection_cer < best_cer, selection_cer < best_cer - min_delta


def save_model(directory: Path, model: VisionEncoderDecoderModel, processor: TrOCRProcessor, recipe: dict[str, object]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory)
    processor.save_pretrained(directory)
    write_recipe(directory, recipe)


def append_csv(path: Path, row: dict[str, object]) -> None:
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def write_predictions(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["line_id", "reference", "prediction"])
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    check_args(args)
    today = dt.date.today().strftime("%Y%m%d")
    output_dir = (args.output_dir or PROJECT_ROOT / "outputs" / "checkpoints" / f"stage1_v2_{today}").resolve()
    latest_dir, best_dir = output_dir / "latest_checkpoint", output_dir / "best_model"
    config_path = output_dir / "run_config.json"
    run_config = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()}
    run_config["output_dir"] = str(output_dir)

    if args.resume:
        if not (latest_dir / STATE_FILE).is_file() or not config_path.is_file():
            raise FileNotFoundError(f"Nothing to resume: {latest_dir / STATE_FILE} or {config_path} is missing.")
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        differing = sorted(k for k in run_config if k not in RESUMABLE_ARGS and saved.get(k) != run_config[k])
        if differing:
            raise ValueError(f"Cannot resume: these settings differ from run_config.json: {', '.join(differing)}")
    elif output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing run directory: {output_dir}")

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = pick_dtype(args.precision, device)
    local_files_only = not args.allow_model_download
    processor = TrOCRProcessor.from_pretrained(MODEL_NAME, local_files_only=local_files_only)

    processed_dir = PROJECT_ROOT / "data" / "processed"
    print(f"Writer-independent split check passed: {validate_writer_independent_splits(processed_dir)}")
    margin_prob = args.augment_prob if args.margin_prob is None else args.margin_prob
    augment = (
        LineAugmenter(args.augment_prob, seed=args.seed, margin_probability=margin_prob)
        if args.augment_prob > 0 or margin_prob > 0 else None
    )
    photo_augment = PhotoAugmenter(args.photo_aug_prob, seed=args.seed) if args.photo_aug_prob > 0 else None
    common = dict(label_format=args.label_format, preprocessing=args.preprocessing)
    if args.mix:
        weights = parse_mix(args.mix)
        components = build_components(
            sorted(weights), processor, augment=augment, photo_augment=photo_augment,
            synthetic_seed=args.seed, **common,
        )
        iam_share = weights.get("iam", 0) / sum(weights.values())
        epoch_lines = args.epoch_lines or (round(len(components["iam"]) / iam_share) if iam_share else 20000)
        mixed = MixedLineDataset(components, weights, epoch_lines, seed=args.seed)
        mixture_note = mixed.describe()
        train_dataset = limit_dataset(mixed, args.max_train_samples)
    else:
        train_dataset = limit_dataset(
            IAMTrOCRDataset(processed_dir / "train.csv", processor, augment=augment, photo_augment=photo_augment, **common),
            args.max_train_samples)
        mixture_note = "IAM train only"
    validation_dataset = IAMTrOCRDataset(processed_dir / "validation.csv", processor, **common)
    val_indices = validation_subset_indices(len(validation_dataset), args.val_subset, seed=args.seed)
    if args.max_val_samples is not None:
        val_indices = val_indices[: args.max_val_samples]

    extra_dataset = extra_indices = None
    if args.val_extra_csv is not None:
        extra_root = args.val_extra_root or args.val_extra_csv.resolve().parents[1]
        extra_dataset = IAMTrOCRDataset(args.val_extra_csv, processor, project_root=extra_root, **common)
        extra_indices = validation_subset_indices(len(extra_dataset), args.val_extra_subset, seed=args.seed)
        if args.max_val_samples is not None:
            extra_indices = extra_indices[: args.max_val_samples]
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", collate_fn=collate_batch, generator=generator,
        worker_init_fn=WorkerSeeder(args.seed) if args.num_workers else None,
        persistent_workers=args.num_workers > 0,
    )
    steps_per_epoch = -(-len(train_loader) // args.gradient_accumulation_steps)
    total_steps = steps_per_epoch * args.epochs

    if args.resume:
        model = VisionEncoderDecoderModel.from_pretrained(latest_dir, local_files_only=True)
    elif args.init_checkpoint is not None:
        # Continue from a finished run: v4 starts at the v3 best_model, not from scratch.
        model = VisionEncoderDecoderModel.from_pretrained(args.init_checkpoint, local_files_only=True)
    else:
        model = get_model(processor, MODEL_NAME, label_format=args.label_format, local_files_only=local_files_only)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)
    model.train()

    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and "norm" not in n.lower()]
    no_decay = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and "norm" not in n.lower())]
    # Fused AdamW: no multi-tensor temporaries, about 1 GB lower peak than the default on this model.
    optimizer = AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.learning_rate, fused=device.type == "cuda",
    )
    scheduler = build_scheduler(optimizer, total_steps, args.warmup_ratio, args.schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    recipe = {
        "base_model": MODEL_NAME,
        "initialised_from": str(args.init_checkpoint) if args.init_checkpoint else MODEL_NAME,
        "mixture": args.mix or "iam",
        "label_format": args.label_format,
        "decoder_start_token_id": int(model.config.decoder_start_token_id),
        "preprocessing": args.preprocessing,
        "validation_decoder": args.val_decoder,
    }
    start_epoch, global_step, best_cer, stale_epochs = 1, 0, float("inf"), 0
    # True once an epoch has met --val-cer-limit; from then on only such epochs compete.
    best_meets_limit = args.val_cer_limit is None
    if args.resume:
        state = torch.load(latest_dir / STATE_FILE, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, global_step = state["epoch"] + 1, state["global_step"]
        best_cer, stale_epochs = state["best_validation_cer"], state["epochs_without_improvement"]
        best_meets_limit = state.get("best_meets_val_cer_limit", args.val_cer_limit is None)
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        generator.set_state(state["loader_rng"])
        if augment is not None:
            augment.rng.setstate(state["augment_rng"])
        if total_steps != state["total_steps"]:
            raise ValueError("Cannot resume with a different number of epochs: the LR schedule depends on it.")
        print(f"Resuming after epoch {state['epoch']} (best CER {best_cer:.4f}, {stale_epochs} stale epoch(s)).")
    else:
        output_dir.mkdir(parents=True)
        run_config.update(git_commit=git_commit(), started=dt.datetime.now().isoformat(timespec="seconds"),
                          training_samples=len(train_dataset), validation_subset_samples=len(val_indices), total_optimizer_steps=total_steps)
        config_path.write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
        (output_dir / "validation_subset.json").write_text(
            json.dumps([str(validation_dataset.data.iloc[i]["line_id"]) for i in val_indices]) + "\n", encoding="utf-8")

    print(
        f"Model: {MODEL_NAME} | device: {device} | autocast: {amp_dtype} | gradient checkpointing: {args.gradient_checkpointing}\n"
        f"Label format: {args.label_format} (decoder start {model.config.decoder_start_token_id}) | preprocessing: {args.preprocessing} | "
        f"augment p={args.augment_prob} (crop margin p={margin_prob}, photo p={args.photo_aug_prob})\n"
        f"Training data: {mixture_note}\n"
        f"Initialised from: {args.init_checkpoint or MODEL_NAME}\n"
        f"Train {len(train_dataset)} lines, batch {args.batch_size} x {args.gradient_accumulation_steps} = {args.batch_size * args.gradient_accumulation_steps}, "
        f"{steps_per_epoch} optimizer steps/epoch, {total_steps} total, lr {args.learning_rate} ({args.schedule}, warmup {args.warmup_ratio:.0%})\n"
        f"Validation: {len(val_indices)} fixed lines, decoder {args.val_decoder}\nOutput: {output_dir}"
    )

    history_path = output_dir / "training_history.csv"
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.monotonic()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        total_loss, seen = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch_index, batch in enumerate(progress, start=1):
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
                logits = model(pixel_values=pixel_values, labels=labels).logits
            loss = smoothed_loss(logits, labels, args.label_smoothing)
            group_start = (batch_index - 1) // args.gradient_accumulation_steps * args.gradient_accumulation_steps
            group_size = min(args.gradient_accumulation_steps, len(train_loader) - group_start)
            scaler.scale(loss / group_size).backward()
            total_loss += loss.item() * len(labels)
            seen += len(labels)
            if batch_index % args.gradient_accumulation_steps == 0 or batch_index == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            progress.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")
        train_minutes = (time.monotonic() - epoch_started) / 60

        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            move_optimizer_state(optimizer, "cpu")
            torch.cuda.empty_cache()
        metrics, rows = validate(model, processor, validation_dataset, val_indices, args, device, amp_dtype)
        if extra_dataset is not None:
            extra_metrics, extra_rows = validate(
                model, processor, extra_dataset, extra_indices, args, device, amp_dtype, prefix="real")
            metrics.update(extra_metrics)
            rows.extend({**row, "line_id": f"real:{row['line_id']}"} for row in extra_rows)
        # With a real-photo validation set, selection balances the two: a run
        # that only chases IAM would undo the point of the v4 mixture.
        metrics["selection_cer"] = (
            metrics["validation_cer"] if extra_dataset is None
            else (metrics["validation_cer"] + metrics["real_cer"]) / 2
        )
        if device.type == "cuda":
            move_optimizer_state(optimizer, device)
        # An epoch that breaks the IAM constraint is never selected, whatever its
        # mixture score; the first epoch that keeps it always beats one that did not.
        meets_limit = args.val_cer_limit is None or metrics["validation_cer"] <= args.val_cer_limit
        metrics["meets_val_cer_limit"] = meets_limit
        accepted, improved = selection_decision(
            metrics["selection_cer"], meets_limit, best_cer, best_meets_limit, args.min_delta)
        if accepted:
            best_cer, best_meets_limit = metrics["selection_cer"], meets_limit
            save_model(best_dir, model, processor, {**recipe, "epoch": epoch, **metrics})
            print("Best model updated." if meets_limit
                  else f"Best model updated (IAM val CER {metrics['validation_cer']:.4f} is still above "
                       f"the {args.val_cer_limit:.4f} limit; it will be replaced by the first epoch that meets it).")
        elif not meets_limit:
            print(f"Not selectable: IAM val CER {metrics['validation_cer']:.4f} is above the {args.val_cer_limit:.4f} limit.")
        stale_epochs = 0 if improved else stale_epochs + 1
        save_model(latest_dir, model, processor, {**recipe, "epoch": epoch, **metrics})
        torch.save({
            "epoch": epoch, "global_step": global_step, "total_steps": total_steps,
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "best_validation_cer": best_cer, "best_meets_val_cer_limit": best_meets_limit,
            "epochs_without_improvement": stale_epochs,
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
            "loader_rng": generator.get_state(), "augment_rng": augment.rng.getstate() if augment is not None else None,
        }, latest_dir / STATE_FILE)
        write_predictions(output_dir / f"validation_epoch{epoch:02d}.csv", rows)
        row = {
            "epoch": epoch, "global_step": global_step, "train_loss_smoothed": total_loss / seen, **metrics,
            "learning_rate": scheduler.get_last_lr()[0], "train_minutes": train_minutes,
            "epoch_minutes": (time.monotonic() - epoch_started) / 60,
            "peak_gpu_gb": torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0,
        }
        append_csv(history_path, row)
        real_note = (
            f"real CER {metrics['real_cer']:.4f} WER {metrics['real_wer']:.4f} | " if extra_dataset is not None else ""
        )
        print(
            f"Epoch {epoch}: train loss {row['train_loss_smoothed']:.4f} | val loss {metrics['validation_loss']:.4f} | "
            f"CER {metrics['validation_cer']:.4f} WER {metrics['validation_wer']:.4f} "
            f"(strict {metrics['validation_strict_cer']:.4f}/{metrics['validation_strict_wer']:.4f}) | "
            f"empty {metrics['validation_empty_rate']:.2%} repeated {metrics['validation_repeated_phrase_rate']:.2%} | "
            f"{real_note}best selection CER {best_cer:.4f} | {row['epoch_minutes']:.1f} min, peak {row['peak_gpu_gb']:.2f} GB"
        )
        if args.stop_after_epoch is not None and epoch >= args.stop_after_epoch and epoch < args.epochs:
            print(f"Paused after epoch {epoch} (--stop-after-epoch). Continue with the same command plus --resume.")
            return
        if stale_epochs >= args.patience:
            print(f"Early stopping after {args.patience} epoch(s) without a validation CER improvement.")
            break
    if args.val_cer_limit is not None and not best_meets_limit:
        print(f"WARNING: no epoch kept the main validation CER at or below {args.val_cer_limit:.4f}. "
              f"best_model is the best epoch regardless; the mixture or the learning rate has to change.")
    print(f"Done. Best selection CER {best_cer:.4f}. Evaluate {best_dir} on full validation with scripts/evaluate_ocr_checkpoints.py.")


if __name__ == "__main__":
    try:
        main()
    except torch.OutOfMemoryError:
        print("CUDA out of memory. Reduce --batch-size (raise --gradient-accumulation-steps to keep the effective batch) or --val-batch-size.")
        raise SystemExit(1)
