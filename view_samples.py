import os
import csv
import random
from PIL import Image
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

DATASET_DIR = r"C:\Users\USER\Desktop\amirta notes\S7\OCR\Intelligent-OCR\processed_dataset"

CSV_PATH = os.path.join(
    DATASET_DIR,
    "labels.csv"
)

IMAGE_DIR = os.path.join(
    DATASET_DIR,
    "images"
)


# ============================================================
# LOAD LABELS
# ============================================================

samples = []

with open(
    CSV_PATH,
    "r",
    encoding="utf-8"
) as file:

    reader = csv.DictReader(file)

    for row in reader:
        samples.append(row)


print("Total samples:", len(samples))


# ============================================================
# SELECT RANDOM SAMPLES
# ============================================================

random.seed(42)

num_samples = min(10, len(samples))

selected = random.sample(
    samples,
    num_samples
)


# ============================================================
# DISPLAY SAMPLES
# ============================================================

for sample in selected:

    image_path = os.path.join(
        DATASET_DIR,
        sample["image_path"]
    )

    text = sample["text"]

    image = Image.open(image_path)

    print()
    print("=" * 70)
    print("Image:", sample["image_path"])
    print("Writer:", sample["writer_id"])
    print("Form:", sample["form_id"])
    print("Line:", sample["line_id"])
    print("Text:", text)
    print("Image size:", image.size)

    plt.figure(figsize=(14, 3))

    plt.imshow(
        image,
        cmap="gray"
    )

    plt.axis("off")

    plt.title(
        text,
        fontsize=10
    )

    plt.show()