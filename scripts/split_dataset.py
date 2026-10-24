"""Create writer-independent IAM train, validation, and test CSVs."""

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def main() -> None:
    labels = pd.read_csv(PROCESSED_DIR / "labels.csv")
    writers = labels.writer_id.unique()
    np.random.default_rng(42).shuffle(writers)
    train_end, validation_end = int(len(writers) * 0.70), int(len(writers) * 0.85)
    for filename, assigned_writers in (("train.csv", writers[:train_end]), ("validation.csv", writers[train_end:validation_end]), ("test.csv", writers[validation_end:])):
        split = labels[labels.writer_id.isin(assigned_writers)]
        split.to_csv(PROCESSED_DIR / filename, index=False)
        print(f"{filename}: {len(split)} samples, {len(assigned_writers)} writers")


if __name__ == "__main__":
    main()
