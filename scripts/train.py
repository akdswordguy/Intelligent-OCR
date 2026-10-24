"""Fine-tune TrOCR Base Stage1 on IAM train.csv and validate on validation.csv."""

import argparse
import csv
import re
import sys
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm
from transformers import TrOCRProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.trocr_dataset import IAMTrOCRDataset  # noqa: E402
from src.data.split_validation import validate_writer_independent_splits  # noqa: E402
from src.metrics import compute_cer_wer  # noqa: E402
from src.model import MODEL_NAME, get_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--num-workers", type=int, default=0, help="Keep 0 on Windows unless worker loading is verified.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional smoke-test cap; never changes CSVs.")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Optional smoke-test cap; never changes CSVs.")
    parser.add_argument("--max-generation-tokens", type=int, default=128)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--patience", type=int, default=3, help="Stop after this many validation epochs without a CER improvement.")
    parser.add_argument("--min-delta", type=float, default=0.001, help="Minimum CER improvement to reset early stopping.")
    parser.add_argument("--output-dir", type=Path, default=None, help="New experiment directory; existing directories are never overwritten.")
    parser.add_argument("--allow-model-download", action="store_true", help="Allow Transformers to download MODEL_NAME if absent from the local cache.")
    return parser.parse_args()


def limit_dataset(dataset: Dataset, maximum: int | None, name: str) -> Dataset:
    if maximum is None:
        return dataset
    if maximum < 1:
        raise ValueError(f"{name} must be at least 1 when provided.")
    return Subset(dataset, range(min(maximum, len(dataset))))


def build_loader(dataset: Dataset, args: argparse.Namespace, shuffle: bool, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        batch["pixel_values"].to(device, non_blocking=True),
        batch["labels"].to(device, non_blocking=True),
    )


def validate(model: torch.nn.Module, loader: DataLoader, processor: TrOCRProcessor, device: torch.device, args: argparse.Namespace) -> tuple[float, float, float, float, float]:
    model.eval()
    total_loss = 0.0
    references: list[str] = []
    predictions: list[str] = []
    sample_count = 0
    amp_enabled = device.type == "cuda"

    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation", leave=False):
            pixel_values, labels = move_batch(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                outputs = model(pixel_values=pixel_values, labels=labels)
                generated_ids = model.generate(
                    pixel_values=pixel_values,
                    num_beams=args.num_beams,
                    max_new_tokens=args.max_generation_tokens,
                    repetition_penalty=1.0,
                    no_repeat_ngram_size=0,
                    length_penalty=1.0,
                    early_stopping=args.num_beams > 1,
                )
            total_loss += outputs.loss.item() * pixel_values.shape[0]
            sample_count += pixel_values.shape[0]

            decoded_labels = labels.detach().clone().cpu()
            decoded_labels[decoded_labels == -100] = processor.tokenizer.pad_token_id
            references.extend(processor.batch_decode(decoded_labels, skip_special_tokens=True))
            predictions.extend(processor.batch_decode(generated_ids.detach().cpu(), skip_special_tokens=True))

    validation_loss = total_loss / sample_count
    cer, wer = compute_cer_wer(references, predictions)
    repeated_phrase = re.compile(r"\b([\w']+)(?:\s+\1){2,}\b", re.IGNORECASE | re.UNICODE)
    total_empty = sum(not prediction.strip() for prediction in predictions)
    total_repeated = sum(bool(repeated_phrase.search(prediction)) for prediction in predictions)
    return validation_loss, cer, wer, total_empty / sample_count, total_repeated / sample_count


def save_model(directory: Path, model: torch.nn.Module, processor: TrOCRProcessor) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory)
    processor.save_pretrained(directory)


def save_history_row(path: Path, row: dict[str, float | int]) -> None:
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.gradient_accumulation_steps < 1 or args.num_beams < 1 or args.patience < 1:
        raise ValueError("epochs, batch size, gradient accumulation steps, num beams, and patience must be positive.")
    if args.min_delta < 0 or args.learning_rate <= 0 or args.max_generation_tokens < 1:
        raise ValueError("min-delta must be nonnegative; learning rate and generation-token limit must be positive.")

    output_dir = (args.output_dir or (PROJECT_ROOT / "outputs" / "checkpoints" / "iam_stage1_recovery")).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing experiment directory: {output_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    print(f"Model: {MODEL_NAME}\nDevice: {device}\nMixed precision: {amp_enabled}")
    print(f"GPU batch size: {args.batch_size}; effective batch size: {args.batch_size * args.gradient_accumulation_steps}")
    print(f"Generation:\n  num_beams: {args.num_beams}\n  max_new_tokens: {args.max_generation_tokens}\n  early_stopping: {args.num_beams > 1}")

    local_files_only = not args.allow_model_download
    processor = TrOCRProcessor.from_pretrained(MODEL_NAME, local_files_only=local_files_only)
    processed_dir = PROJECT_ROOT / "data" / "processed"
    split_writer_counts = validate_writer_independent_splits(processed_dir)
    print(f"Writer-independent split check passed: {split_writer_counts}")
    train_dataset = limit_dataset(IAMTrOCRDataset(processed_dir / "train.csv", processor), args.max_train_samples, "max_train_samples")
    validation_dataset = limit_dataset(IAMTrOCRDataset(processed_dir / "validation.csv", processor), args.max_val_samples, "max_val_samples")
    train_loader = build_loader(train_dataset, args, shuffle=True, device=device)
    validation_loader = build_loader(validation_dataset, args, shuffle=False, device=device)
    print(f"Training samples: {len(train_dataset)}; validation samples: {len(validation_dataset)}")

    model = get_model(processor, MODEL_NAME, local_files_only=local_files_only).to(device)
    output_dir.mkdir(parents=True)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_model_dir = output_dir / "best_model"
    latest_checkpoint_dir = output_dir / "latest_checkpoint"
    history_path = output_dir / "training_history.csv"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    best_cer = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        print(f"\n{'=' * 50}\nEPOCH {epoch}/{args.epochs}\n{'=' * 50}\nTraining...")
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_train_loss = 0.0
        train_sample_count = 0
        if amp_enabled:
            torch.cuda.reset_peak_memory_stats(device)

        progress = tqdm(train_loader, desc=f"Train {epoch}/{args.epochs}")
        for batch_index, batch in enumerate(progress, start=1):
            pixel_values, labels = move_batch(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss
            total_train_loss += loss.item() * pixel_values.shape[0]
            train_sample_count += pixel_values.shape[0]
            accumulation_group_start = ((batch_index - 1) // args.gradient_accumulation_steps) * args.gradient_accumulation_steps
            accumulation_group_size = min(args.gradient_accumulation_steps, len(train_loader) - accumulation_group_start)
            scaler.scale(loss / accumulation_group_size).backward()

            if batch_index % args.gradient_accumulation_steps == 0 or batch_index == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            progress.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = total_train_loss / train_sample_count
        print(f"Train Loss: {train_loss:.6f}\nValidating...")
        validation_loss, validation_cer, validation_wer, empty_rate, repeated_rate = validate(model, validation_loader, processor, device, args)
        print(
            f"Validation Loss: {validation_loss:.6f}\nValidation CER: {validation_cer:.6f}"
            f"\nValidation WER: {validation_wer:.6f}\nEmpty output rate: {empty_rate:.4%}"
            f"\nRepeated phrase rate: {repeated_rate:.4%}"
        )

        meaningful_improvement = validation_cer < best_cer - args.min_delta
        row = {
            "epoch": epoch,
            "training_samples": len(train_dataset),
            "validation_samples": len(validation_dataset),
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_cer": validation_cer,
            "validation_wer": validation_wer,
            "validation_empty_rate": empty_rate,
            "validation_repeated_phrase_rate": repeated_rate,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        save_history_row(history_path, row)
        save_model(latest_checkpoint_dir, model, processor)

        if validation_cer < best_cer:
            best_cer = validation_cer
            save_model(best_model_dir, model, processor)
            print("Best model updated.")
        torch.save({"epoch": epoch, "optimizer_state_dict": optimizer.state_dict(), "scaler_state_dict": scaler.state_dict(), "best_validation_cer": best_cer}, latest_checkpoint_dir / "training_state.pt")
        if meaningful_improvement:
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        print(f"Best Validation CER: {best_cer:.6f}")
        if amp_enabled:
            print(f"Peak GPU memory: {torch.cuda.max_memory_allocated(device) / 1024**3:.2f} GB")
        if epochs_without_improvement >= args.patience:
            print(f"Early stopping after {args.patience} epoch(s) without validation CER improvement.")
            break


if __name__ == "__main__":
    try:
        main()
    except torch.OutOfMemoryError:
        print("CUDA out of memory. Reduce --batch-size; if needed, reduce --max-generation-tokens. Gradient accumulation can preserve the effective batch size.")
        raise SystemExit(1)
    except RuntimeError as error:
        if "out of memory" in str(error).lower():
            print("CUDA out of memory. Reduce --batch-size; if needed, reduce --max-generation-tokens. Gradient accumulation can preserve the effective batch size.")
            raise SystemExit(1) from error
        raise
