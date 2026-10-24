"""Validate the relocated IAM dataset without modifying it."""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EXPECTED_COUNTS = {"labels.csv": 13353, "train.csv": 9350, "validation.csv": 2078, "test.csv": 1925}


def resolve_image_path(value: str) -> Path:
    raw = Path(str(value).replace("\\", "/"))
    return raw if raw.is_absolute() else PROCESSED_DIR / raw


def main() -> None:
    failures: list[str] = []
    image_count = sum(1 for _ in (PROCESSED_DIR / "images").rglob("*.png"))
    print(f"Cropped line images: {image_count}")
    if image_count != 13353:
        failures.append(f"expected 13,353 images, found {image_count}")
    frames: dict[str, pd.DataFrame] = {}
    for filename, expected_count in EXPECTED_COUNTS.items():
        frame = pd.read_csv(PROCESSED_DIR / filename)
        frames[filename] = frame
        print(f"{filename}: {len(frame)} rows")
        if len(frame) != expected_count:
            failures.append(f"{filename}: expected {expected_count}, found {len(frame)}")
        missing = {"image_path", "text", "writer_id", "form_id", "line_id"} - set(frame.columns)
        if missing:
            failures.append(f"{filename}: missing columns {sorted(missing)}")
        missing_images = sum(not resolve_image_path(value).is_file() for value in frame["image_path"])
        print(f"  missing referenced images: {missing_images}")
        if missing_images:
            failures.append(f"{filename}: {missing_images} image paths are missing")
    train, validation, test = (frames[name] for name in ("train.csv", "validation.csv", "test.csv"))
    for name, left, right in (("train/validation", train, validation), ("train/test", train, test), ("validation/test", validation, test)):
        overlap = set(left.writer_id) & set(right.writer_id)
        print(f"Writer overlap ({name}): {len(overlap)}")
        if overlap:
            failures.append(f"writer overlap in {name}")
    if failures:
        print("FAILURE:\n- " + "\n- ".join(failures))
        raise SystemExit(1)
    print("SUCCESS: dataset audit passed.")


if __name__ == "__main__":
    main()
