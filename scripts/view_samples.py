"""Display random processed IAM line samples."""

from pathlib import Path
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def main() -> None:
    samples = pd.read_csv(PROCESSED_DIR / "labels.csv").sample(n=10, random_state=42)
    for _, sample in samples.iterrows():
        with Image.open(PROCESSED_DIR / Path(str(sample.image_path).replace("\\", "/"))) as image:
            plt.figure(figsize=(14, 3))
            plt.imshow(image, cmap="gray")
        plt.title(sample.text)
        plt.axis("off")
        plt.show()


if __name__ == "__main__":
    main()
