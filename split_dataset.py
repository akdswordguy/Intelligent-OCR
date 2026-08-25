import pandas as pd
import numpy as np
import os


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_CSV = "processed_dataset/labels.csv"

OUTPUT_DIR = "processed_dataset"

TRAIN_CSV = os.path.join(
    OUTPUT_DIR,
    "train.csv"
)

VALIDATION_CSV = os.path.join(
    OUTPUT_DIR,
    "validation.csv"
)

TEST_CSV = os.path.join(
    OUTPUT_DIR,
    "test.csv"
)

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_CSV)

print("Total samples:", len(df))
print("Total writers:", df["writer_id"].nunique())


# ============================================================
# GET UNIQUE WRITERS
# ============================================================

writers = df["writer_id"].unique()

print("\nUnique writers:", len(writers))


# ============================================================
# SHUFFLE WRITERS
# ============================================================

rng = np.random.default_rng(RANDOM_SEED)

rng.shuffle(writers)


# ============================================================
# CALCULATE SPLIT SIZES
# ============================================================

total_writers = len(writers)

train_count = int(
    total_writers * TRAIN_RATIO
)

validation_count = int(
    total_writers * VALIDATION_RATIO
)

test_count = (
    total_writers
    - train_count
    - validation_count
)


# ============================================================
# SPLIT WRITERS
# ============================================================

train_writers = writers[
    :train_count
]

validation_writers = writers[
    train_count:
    train_count + validation_count
]

test_writers = writers[
    train_count + validation_count:
]


# ============================================================
# CREATE DATAFRAME SPLITS
# ============================================================

train_df = df[
    df["writer_id"].isin(train_writers)
].copy()

validation_df = df[
    df["writer_id"].isin(validation_writers)
].copy()

test_df = df[
    df["writer_id"].isin(test_writers)
].copy()


# ============================================================
# SAVE
# ============================================================

train_df.to_csv(
    TRAIN_CSV,
    index=False
)

validation_df.to_csv(
    VALIDATION_CSV,
    index=False
)

test_df.to_csv(
    TEST_CSV,
    index=False
)


# ============================================================
# REPORT
# ============================================================

print("\n" + "=" * 60)
print("DATASET SPLIT")
print("=" * 60)

print(
    f"\nTraining:"
    f"\n  Writers: {len(train_writers)}"
    f"\n  Lines:   {len(train_df)}"
)

print(
    f"\nValidation:"
    f"\n  Writers: {len(validation_writers)}"
    f"\n  Lines:   {len(validation_df)}"
)

print(
    f"\nTest:"
    f"\n  Writers: {len(test_writers)}"
    f"\n  Lines:   {len(test_df)}"
)


# ============================================================
# VERIFY NO WRITER OVERLAP
# ============================================================

train_set = set(train_writers)
validation_set = set(validation_writers)
test_set = set(test_writers)

print("\n" + "=" * 60)
print("WRITER OVERLAP CHECK")
print("=" * 60)

print(
    "Train ∩ Validation:",
    len(train_set & validation_set)
)

print(
    "Train ∩ Test:",
    len(train_set & test_set)
)

print(
    "Validation ∩ Test:",
    len(validation_set & test_set)
)