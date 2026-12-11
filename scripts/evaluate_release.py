"""Run the three benchmarks a checkpoint is judged on, for one or more checkpoints.

Calls the existing evaluators (it adds no metric code of its own) and collects
what they wrote into one comparison table:

1. **IAM full validation** (2,078 lines) - `scripts/evaluate_ocr_checkpoints.py`.
2. **school_notebooks val** (451 lines) - the same evaluator with `--dataset-csv`.
   Its test split (505 lines) is sealed and is read only in a `--final-test-run`,
   alongside IAM's.
3. **The user's real pages** - `scripts/evaluate_realworld.py`, end to end
   (detection + recognition), one page per ground-truth transcript.

GNHK is deliberately absent: its split is image-independent, not
writer-independent, so it is training data only.

    .\\.venv\\Scripts\\python.exe scripts\\evaluate_release.py ^
        --checkpoint v3=outputs\\checkpoints\\stage1_v3_20261121\\best_model ^
        --checkpoint v4=outputs\\checkpoints\\stage1_v4_20261124\\best_model ^
        --output-dir outputs\\evaluation\\release_20261124

Metrics are read back from the summary.json files the evaluators produce, never
from this script's own memory (hard rule 7).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import APP_DEFAULT_DECODER  # noqa: E402

GROUND_TRUTH_DIR = PROJECT_ROOT / "data" / "user_samples" / "ground_truth"
# Where a page's image may live, relative to data/user_samples.
PAGE_IMAGE_PATTERNS = ("realtest_20261122/{name}.jpg", "heldout/{name}.png", "{name}.png", "{name}.jpg")
SCHOOL_VAL_CSV = PROJECT_ROOT / "data" / "derived" / "school_notebooks_en" / "lines" / "val.csv"
# Read only in a --final-test-run, like the IAM test split (CLAUDE.md hard rule 1).
SCHOOL_TEST_CSV = PROJECT_ROOT / "data" / "derived" / "school_notebooks_en" / "lines" / "test.csv"
PREPROCESSING = "autocontrast_grayscale"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", action="append", required=True, metavar="NAME=PATH",
                        help="A checkpoint to evaluate; repeat for each one (e.g. v4=outputs/checkpoints/.../best_model).")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the run (never overwritten).")
    parser.add_argument("--decoder", default=APP_DEFAULT_DECODER)
    parser.add_argument("--limit", type=int, default=None, help="Smoke test: cap the line count of the two line benchmarks.")
    parser.add_argument("--skip", nargs="*", default=(), choices=("iam", "school", "pages"), help="Benchmarks to leave out.")
    parser.add_argument("--gt-crops-dir", type=Path, default=None,
                        help="Ground-truth line crops for the real pages, so recognition is scored on boxes known to be "
                             "right and the gap to end-to-end is what line detection costs "
                             "(scripts/make_gold_line_crops.py writes them).")
    parser.add_argument("--final-test-run", type=str, default=None, metavar="REASON",
                        help="Also read the sealed test splits - IAM's and school_notebooks' - once, recording who "
                             "asked and why. Validation is what every decision is made on (CLAUDE.md hard rule 1); "
                             "this only reports.")
    return parser.parse_args(argv)


def resolve_checkpoints(values: list[str]) -> dict[str, Path]:
    checkpoints: dict[str, Path] = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator:
            raise SystemExit(f"--checkpoint needs NAME=PATH, got {value!r}")
        resolved = Path(path).resolve()
        if not resolved.is_dir():
            raise SystemExit(f"Checkpoint directory not found: {resolved}")
        checkpoints[name] = resolved
    return checkpoints


def user_pages() -> list[tuple[str, Path, Path]]:
    """Every page that has a ground-truth transcript, with the image that belongs to it."""
    pages: list[tuple[str, Path, Path]] = []
    for gt_path in sorted(GROUND_TRUTH_DIR.glob("*.txt")):
        name = gt_path.stem
        for pattern in PAGE_IMAGE_PATTERNS:
            image = GROUND_TRUTH_DIR.parent / pattern.format(name=name)
            if image.is_file():
                pages.append((name, image, gt_path))
                break
        else:
            print(f"  (no image found for ground truth {name}; skipped)")
    return pages


def run(command: list[str], label: str) -> None:
    print(f"\n=== {label}\n    {' '.join(command[1:])}", flush=True)
    result = subprocess.run(command, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        raise SystemExit(f"{label} failed with exit code {result.returncode}")


def line_metrics(summary_path: Path, decoder: str) -> dict[str, object]:
    """The entry for ``decoder`` in an evaluate_ocr_checkpoints summary."""
    if not summary_path.is_file():
        return {}
    for entry in json.loads(summary_path.read_text(encoding="utf-8")):
        if entry.get("decoder") == decoder and entry.get("preprocessing") == PREPROCESSING:
            return entry
    return {}


def page_metrics(summary_path: Path) -> dict[str, object]:
    if not summary_path.is_file():
        return {}
    return json.loads(summary_path.read_text(encoding="utf-8")).get("aggregate", {})


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    checkpoints = resolve_checkpoints(args.checkpoint)
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise SystemExit(f"Refusing to overwrite an existing evaluation directory: {output_dir}")
    pages = user_pages() if "pages" not in args.skip else []
    python = sys.executable

    results: dict[str, dict[str, dict[str, object]]] = {}
    for name, checkpoint in checkpoints.items():
        target = output_dir / name
        results[name] = {}

        if "iam" not in args.skip:
            iam_dir = target / "iam_validation"
            command = [python, "scripts/evaluate_ocr_checkpoints.py",
                       "--candidate-checkpoint", str(checkpoint), "--checkpoints", "candidate",
                       "--preprocessors", PREPROCESSING, "--decoders", args.decoder,
                       "--output-dir", str(iam_dir)]
            if args.limit:
                command += ["--limit", str(args.limit)]
            run(command, f"{name}: IAM validation")
            results[name]["iam_validation"] = line_metrics(iam_dir / "summary.json", args.decoder)

            if args.final_test_run:
                test_dir = target / "iam_test"
                command = [python, "scripts/evaluate_ocr_checkpoints.py",
                           "--split", "test", "--final-test-run", args.final_test_run,
                           "--candidate-checkpoint", str(checkpoint), "--checkpoints", "candidate",
                           "--preprocessors", PREPROCESSING, "--decoders", args.decoder,
                           "--output-dir", str(test_dir)]
                run(command, f"{name}: IAM TEST (sealed split)")
                results[name]["iam_test"] = line_metrics(test_dir / "summary.json", args.decoder)

        if "school" not in args.skip:
            school_dir = target / "school_notebooks_val"
            command = [python, "scripts/evaluate_ocr_checkpoints.py",
                       "--candidate-checkpoint", str(checkpoint), "--checkpoints", "candidate",
                       "--preprocessors", PREPROCESSING, "--decoders", args.decoder,
                       "--dataset-csv", str(SCHOOL_VAL_CSV), "--dataset-name", "school_notebooks/val",
                       "--output-dir", str(school_dir)]
            if args.limit:
                command += ["--limit", str(args.limit)]
            run(command, f"{name}: school_notebooks val")
            results[name]["school_notebooks_val"] = line_metrics(school_dir / "summary.json", args.decoder)

            if args.final_test_run:
                school_test_dir = target / "school_notebooks_test"
                command = [python, "scripts/evaluate_ocr_checkpoints.py",
                           "--final-test-run", args.final_test_run,
                           "--candidate-checkpoint", str(checkpoint), "--checkpoints", "candidate",
                           "--preprocessors", PREPROCESSING, "--decoders", args.decoder,
                           "--dataset-csv", str(SCHOOL_TEST_CSV), "--dataset-name", "school_notebooks/test",
                           "--output-dir", str(school_test_dir)]
                run(command, f"{name}: school_notebooks TEST (sealed split)")
                results[name]["school_notebooks_test"] = line_metrics(school_test_dir / "summary.json", args.decoder)

        if pages:
            pages_dir = target / "real_pages"
            command = [python, "scripts/evaluate_realworld.py",
                       "--checkpoint", str(checkpoint), "--decoder", args.decoder,
                       "--output-dir", str(pages_dir)]
            if args.gt_crops_dir is not None:
                command += ["--gt-crops-dir", str(args.gt_crops_dir)]
            for page_name, image, gt_path in pages:
                command += ["--page", page_name, str(image), str(gt_path)]
            run(command, f"{name}: real pages ({len(pages)})")
            results[name]["real_pages"] = page_metrics(pages_dir / "summary.json")

    (output_dir / "comparison.json").write_text(
        json.dumps({"decoder": args.decoder, "preprocessing": PREPROCESSING,
                    "final_test_run": args.final_test_run,
                    "gt_crops_dir": str(args.gt_crops_dir) if args.gt_crops_dir else None,
                    "checkpoints": {name: str(path) for name, path in checkpoints.items()},
                    "results": results}, indent=2) + "\n", encoding="utf-8")

    print("\n=== Summary (decoder " + args.decoder + ")")
    header = (f"{'checkpoint':<12}{'IAM val CER':>13}{'WER':>8}{'school CER':>12}{'WER':>8}"
              f"{'pages e2e CER':>15}{'WER':>8}{'gold crop CER':>15}{'WER':>8}")
    if args.final_test_run:
        header += f"{'IAM TEST CER':>14}{'WER':>8}{'school TEST CER':>17}{'WER':>8}"
    print(header)
    for name in checkpoints:
        iam = results[name].get("iam_validation", {})
        test = results[name].get("iam_test", {})
        school = results[name].get("school_notebooks_val", {})
        school_test = results[name].get("school_notebooks_test", {})
        real = results[name].get("real_pages", {})

        def show(value: object, width: int = 8) -> str:
            return f"{value:>{width}.4f}" if isinstance(value, (int, float)) else f"{'-':>{width}}"

        row = (f"{name:<12}{show(iam.get('cer'), 13)}{show(iam.get('wer'))}"
               f"{show(school.get('cer'), 12)}{show(school.get('wer'))}"
               f"{show(real.get('e2e_cer'), 15)}{show(real.get('e2e_wer'))}"
               f"{show(real.get('recog_gt_cer'), 15)}{show(real.get('recog_gt_wer'))}")
        if args.final_test_run:
            row += (f"{show(test.get('cer'), 14)}{show(test.get('wer'))}"
                    f"{show(school_test.get('cer'), 17)}{show(school_test.get('wer'))}")
        print(row)
    print(f"\nWritten to {output_dir}")


if __name__ == "__main__":
    main()
