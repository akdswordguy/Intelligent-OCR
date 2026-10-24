"""Re-decode empty validation predictions with special tokens visible.

Reads the per-line CSV of an existing evaluator run, takes the first N lines
whose prediction was empty, and decodes them again with one or more decoder
presets. Raw token ids and tokens (including ``<s>``/``<pad>``/``</s>``) are
written to a new output directory; existing directories are never overwritten.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_ocr_checkpoints import PREPROCESSORS, _image_path, _prepare  # noqa: E402
from src.config import DECODERS  # noqa: E402

CHECKPOINTS = {
    "best_model": PROJECT_ROOT / "outputs" / "checkpoints" / "best_model",
    "latest_checkpoint": PROJECT_ROOT / "outputs" / "checkpoints" / "latest_checkpoint",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Existing evaluator output directory.")
    parser.add_argument("--checkpoint", choices=tuple(CHECKPOINTS), default="best_model")
    parser.add_argument("--preprocessing", choices=PREPROCESSORS, default="autocontrast_grayscale")
    parser.add_argument("--source-decoder", choices=tuple(DECODERS), default="beam4_penalty",
                        help="Decoder whose per-line CSV is searched for empty predictions.")
    parser.add_argument("--decoders", nargs="+", choices=tuple(DECODERS), default=None,
                        help="Decoders to re-run; defaults to the source decoder plus both suppress variants.")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def select_empty_rows(prediction_rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    """Return the first ``count`` rows whose saved prediction is blank."""
    return [row for row in prediction_rows if not row["prediction"].strip()][:count]


def describe_generation(token_ids: list[int], tokens: list[str], special_ids: set[int], pad_id: int) -> dict[str, object]:
    """Summarize one generated sequence; trailing padding from batching is dropped."""
    while token_ids and token_ids[-1] == pad_id:
        token_ids, tokens = token_ids[:-1], tokens[:-1]
    special_count = sum(token in special_ids for token in token_ids)
    return {
        "token_ids": token_ids,
        "tokens": tokens,
        "length": len(token_ids),
        "special_token_count": special_count,
        "only_special_tokens": special_count == len(token_ids),
    }


def main() -> None:
    args = parse_args()
    if args.count < 1:
        raise ValueError("--count must be positive.")
    decoders = args.decoders or list(dict.fromkeys([args.source_decoder, "beam4_suppress", "beam4_bos_suppress"]))
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_dir}")

    source_csv = args.run_dir / f"{args.checkpoint}__{args.preprocessing}__{args.source_decoder}.csv"
    with source_csv.open(newline="", encoding="utf-8") as handle:
        empty_rows = select_empty_rows(list(csv.DictReader(handle)), args.count)
    if not empty_rows:
        raise ValueError(f"No empty predictions in {source_csv}")

    split_path = PROJECT_ROOT / "data" / "processed" / "validation.csv"
    with split_path.open(newline="", encoding="utf-8") as handle:
        image_by_line = {row["line_id"]: row["image_path"] for row in csv.DictReader(handle)}
    images: list[Image.Image] = []
    for row in empty_rows:
        with Image.open(_image_path(split_path, image_by_line[row["line_id"]])) as source:
            images.append(_prepare(source, args.preprocessing))

    from src.inference.trocr_inference import TrOCRInference

    inference = TrOCRInference(CHECKPOINTS[args.checkpoint], device=args.device, local_files_only=True)
    tokenizer = inference.processor.tokenizer
    special_ids = set(tokenizer.all_special_ids)
    records = [{"line_id": row["line_id"], "reference": row["reference"], "decoders": {}} for row in empty_rows]
    for decoder in decoders:
        # One image at a time keeps sequences free of batch padding.
        for record, image in zip(records, images):
            ids = inference.generate_token_ids([image], **DECODERS[decoder])[0].tolist()
            entry = describe_generation(ids, tokenizer.convert_ids_to_tokens(ids), special_ids, tokenizer.pad_token_id)
            entry["raw_text"] = tokenizer.decode(ids, skip_special_tokens=False)
            entry["text"] = tokenizer.decode(ids, skip_special_tokens=True).strip()
            record["decoders"][decoder] = entry

    summary = {}
    for decoder in decoders:
        entries = [record["decoders"][decoder] for record in records]
        summary[decoder] = {
            "lines": len(entries),
            "only_special_tokens": sum(entry["only_special_tokens"] for entry in entries),
            "empty_text": sum(not entry["text"] for entry in entries),
            "first_four_tokens": Counter(" ".join(entry["tokens"][:4]) for entry in entries).most_common(5),
        }
    output_dir.mkdir(parents=True)
    manifest = {
        "source_csv": str(source_csv.resolve()),
        "checkpoint": args.checkpoint,
        "preprocessing": args.preprocessing,
        "decoders": {name: DECODERS[name] for name in decoders},
        "decoder_start_token_id": inference.model.generation_config.decoder_start_token_id,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "raw_tokens.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    for record in records[:5]:
        print(f"\n{record['line_id']} reference: {record['reference']}")
        for decoder, entry in record["decoders"].items():
            print(f"  {decoder}: {ascii(entry['raw_text'][:120])}")
    print(f"\nWrote {len(records)} lines to {output_dir}")


if __name__ == "__main__":
    main()
