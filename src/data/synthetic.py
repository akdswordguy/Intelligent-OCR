"""Synthetic handwritten line images for the v4 training mix.

IAM is 1960s British prose: no personal names outside its own text, no
usernames, no technical vocabulary. Real pages are full of them ("I am aditya
kiran of CSE", "akdswordsguy", "microsporangium"), and those are exactly the
words the model invents around. This module renders such lines with the
SIL Open Font License handwriting fonts in ``data/external/fonts``.

Nothing here is taken from IAM or LOB (hard rule 5): the word lists are written
for this project and the sentence frames are generic.

Rendering: one word at a time onto its own layer, each with its own rotation,
scale and baseline offset, so a line is not a single rigid font run. Colour is
kept (blue, black, pencil grey...) because ``PhotoAugmenter`` works on RGB
before the greyscale preprocessing, exactly as a phone photo does.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS_DIR = Path(__file__).resolve().parents[2] / "data" / "external" / "fonts"

# --- Vocabulary (written for this project; not from IAM or LOB) --------------

INDIAN_GIVEN_NAMES = (
    "Aditya", "Aarav", "Ananya", "Anjali", "Arjun", "Divya", "Gokul", "Harini", "Ishaan", "Kavya",
    "Kiran", "Lakshmi", "Meera", "Nithya", "Pranav", "Priya", "Rahul", "Rohit", "Sanjay", "Saranya",
    "Shreya", "Sneha", "Sreelakshmi", "Varun", "Vishnu", "Abhinav", "Deepak", "Keerthana", "Manoj", "Nandini",
    "Devika", "Athira", "Amrita", "Hari", "Jyothi", "Neeraj", "Parvathy", "Rajesh", "Swathi", "Vaishnavi",
)
INDIAN_SURNAMES = (
    "Kiran", "Nair", "Menon", "Pillai", "Iyer", "Sharma", "Verma", "Reddy", "Rao", "Gupta",
    "Patel", "Singh", "Chandran", "Krishnan", "Dattingal", "Joseph", "Thomas", "Mathew", "Kurian", "Varghese",
    "Prasad", "Bhat", "Shetty", "Kulkarni", "Desai", "Mukherjee", "Banerjee", "Das", "Bose", "Choudhary",
)
OTHER_GIVEN_NAMES = (
    "Alice", "Bruno", "Chen", "Daniel", "Elena", "Farah", "Grace", "Hiroshi", "Ingrid", "James",
    "Karim", "Lucia", "Marco", "Nadia", "Olumide", "Peter", "Qasim", "Rosa", "Sofia", "Tomas",
)
OTHER_SURNAMES = (
    "Andersen", "Baptiste", "Costa", "Dubois", "Eriksson", "Fontaine", "Garcia", "Haddad", "Ivanov", "Jensen",
    "Kowalski", "Lindqvist", "Moreau", "Nakamura", "Okafor", "Petrov", "Rossi", "Silva", "Tanaka", "Weber",
)
USERNAME_STEMS = (
    "swordsguy", "nightowl", "codemonk", "pixelpusher", "shadowfox", "bytehawk", "stormrider", "quietriver",
    "moonlark", "zerocool", "ironleaf", "glasswing", "redpanda", "silverfern", "lonewolf", "starfall",
)
USERNAME_SUFFIXES = ("", "", "_", "007", "99", "2k4", "_dev", "x", "21", "_official")
# Subjects seen on the user's own pages (biology, medicine, engineering).
TECHNICAL_WORDS = (
    "microsporangium", "geitonogamy", "xenogamy", "autogamy", "binucleate", "pollinator", "anther",
    "stigma", "gametophyte", "sporophyte", "chasmogamous", "cleistogamous", "parthenocarpy", "endosperm",
    "aniridia", "trabeculectomy", "keratoconus", "glaucoma", "retinopathy", "anastomosis", "phagocytosis",
    "mitochondria", "chloroplast", "cytokinesis", "osmoregulation", "transpiration", "photolysis",
    "eigenvector", "orthogonal", "asymptotic", "stoichiometry", "thermocouple", "piezoelectric",
    "semiconductor", "amplitude", "capacitance", "impedance", "entropy", "enthalpy", "catalysis",
)
COMMON_WORDS = (
    "the", "a", "of", "and", "to", "in", "is", "are", "was", "for", "with", "that", "this", "it",
    "can", "will", "must", "should", "between", "through", "after", "before", "because", "when",
)
# Frames put these where a sentence needs a thing, so the text stays readable
# English instead of a run of function words.
CONTENT_WORDS = (
    "plant", "cell", "water", "energy", "system", "process", "result", "value", "number", "point",
    "note", "page", "chapter", "figure", "table", "example", "question", "answer", "class", "test",
    "flower", "leaf", "root", "seed", "muscle", "nerve", "blood", "bone", "circuit", "signal",
    "engine", "sample", "diagram", "reaction", "solution", "mixture", "pressure", "current", "force", "report",
)
SENTENCE_FRAMES = (
    "I am {name}",
    "I am {name} of {dept}",
    "my name is {name}",
    "My name is {name} and my username is {user}",
    "Dear {name},",
    "Dear {name}, thank you for your note.",
    "{user} is my username",
    "Please contact {name} at {user}",
    "I am {user}",
    "Name: {name}",
    "Submitted by {name}, {dept}",
    "{name} wrote about {tech} today",
    "{tech} is explained on page {number}",
    "Conditions for {tech} :-",
    "The {tech} of a {word} is {word2}.",
    "Write a note about {tech} in your {word}.",
    "{tech} and {tech2} are not the same thing",
    "Say my name",
    "{word} {word2} {tech} {word}",
)
DEPARTMENTS = ("CSE", "ECE", "EEE", "MBBS", "B.Tech", "Class XII", "S7 CSE", "Biology", "Physics")


@dataclass(frozen=True)
class SyntheticLine:
    image: Image.Image  # RGB, cropped to the writing plus a small margin
    text: str


def _name(rng: random.Random) -> str:
    if rng.random() < 0.6:
        given, surname = rng.choice(INDIAN_GIVEN_NAMES), rng.choice(INDIAN_SURNAMES)
    else:
        given, surname = rng.choice(OTHER_GIVEN_NAMES), rng.choice(OTHER_SURNAMES)
    name = given if rng.random() < 0.25 else f"{given} {surname}"
    return name.lower() if rng.random() < 0.3 else name


def _username(rng: random.Random) -> str:
    stem = rng.choice(USERNAME_STEMS)
    if rng.random() < 0.5:
        stem = rng.choice(("akd", "aditya", "kiran", "the", "mr", "its")) + stem
    return stem + rng.choice(USERNAME_SUFFIXES)


def random_text(rng: random.Random) -> str:
    """One line of text: a frame with names, usernames and technical words, or a plain word run."""
    if rng.random() < 0.25:
        pool = COMMON_WORDS + CONTENT_WORDS
        words = [rng.choice(pool if rng.random() < 0.7 else TECHNICAL_WORDS) for _ in range(rng.randint(4, 11))]
        words[0] = words[0].capitalize()
        return " ".join(words) + rng.choice((".", "", "", ":-"))
    frame = rng.choice(SENTENCE_FRAMES)
    technical = rng.sample(TECHNICAL_WORDS, 2)
    common = rng.sample(CONTENT_WORDS, 2)
    return frame.format(
        name=_name(rng), user=_username(rng), tech=technical[0], tech2=technical[1],
        word=common[0], word2=common[1], dept=rng.choice(DEPARTMENTS), number=rng.randint(1, 350),
    )


# --- Rendering ---------------------------------------------------------------

INK_COLOURS = (
    (28, 36, 92), (18, 44, 130), (10, 10, 30), (40, 40, 48),      # blue and black pen
    (90, 90, 96), (72, 70, 80),                                    # pencil
    (96, 30, 120), (16, 86, 48), (140, 30, 40),                    # purple, green, red pen
)
PAPER_COLOURS = ((252, 251, 247), (248, 246, 238), (255, 255, 255), (244, 243, 236), (250, 246, 232))


def available_fonts(fonts_dir: Path = FONTS_DIR) -> list[Path]:
    """The handwriting fonts installed for synthesis, in a stable order."""
    return sorted(path for path in Path(fonts_dir).glob("*.ttf"))


class HandwritingRenderer:
    """Render one line of text as handwriting, word by word.

    Each word gets its own rotation, scale and baseline offset, and the spaces
    between words vary, so a line is not one rigid font run.
    """

    def __init__(self, fonts: list[Path] | None = None, fonts_dir: Path = FONTS_DIR) -> None:
        self.fonts = list(fonts) if fonts is not None else available_fonts(fonts_dir)
        if not self.fonts:
            raise FileNotFoundError(
                f"No handwriting fonts in {fonts_dir}. Download the SIL Open Font License families first "
                "(see docs/REAL_WORLD_PLAN.md section 4)."
            )
        self._cache: dict[tuple[Path, int], ImageFont.FreeTypeFont] = {}

    def __getstate__(self) -> dict[str, object]:
        # Loaded fonts do not survive pickling to a dataloader worker; the
        # worker reopens them from disk on first use.
        return {**self.__dict__, "_cache": {}}

    def _font(self, path: Path, size: int) -> ImageFont.FreeTypeFont:
        key = (path, size)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(str(path), size)
        return self._cache[key]

    def _word_layer(self, word: str, font: ImageFont.FreeTypeFont, ink: tuple[int, int, int], rng: random.Random) -> Image.Image:
        left, top, right, bottom = font.getbbox(word)
        pad = max(4, font.size // 2)
        layer = Image.new("RGBA", (right - left + 2 * pad, bottom - top + 2 * pad), (0, 0, 0, 0))
        ImageDraw.Draw(layer).text((pad - left, pad - top), word, font=font, fill=(*ink, 255))
        angle = rng.gauss(0, 1.2)
        if abs(angle) > 0.1:
            layer = layer.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
        scale = rng.uniform(0.94, 1.06)
        if abs(scale - 1) > 0.01:
            layer = layer.resize((max(1, round(layer.width * scale)), max(1, round(layer.height * scale))), Image.Resampling.LANCZOS)
        # Cut the transparent border away, so the gap between two words is the
        # gap this renderer asks for and not twice the padding as well.
        return layer.crop(layer.getbbox() or (0, 0, layer.width, layer.height))

    def render(self, text: str, rng: random.Random) -> Image.Image:
        words = text.split() or [" "]
        font_path = rng.choice(self.fonts)
        size = rng.randint(40, 92)
        font = self._font(font_path, size)
        ink = INK_COLOURS[rng.randrange(len(INK_COLOURS))]
        paper = PAPER_COLOURS[rng.randrange(len(PAPER_COLOURS))]
        layers = [self._word_layer(word, font, ink, rng) for word in words]

        # A handwritten word gap is a fraction of the writing's own size; some
        # fonts declare a very wide space, which would scatter the words.
        gaps = [round(size * rng.uniform(0.16, 0.38)) for _ in layers[:-1]]
        offsets = [round(rng.gauss(0, size * 0.035)) for _ in layers]
        width = sum(layer.width for layer in layers) + sum(gaps) + size
        height = max(layer.height for layer in layers) + size + 2 * max(abs(offset) for offset in offsets)
        canvas = Image.new("RGB", (width, height), paper)
        x = size // 2
        for index, layer in enumerate(layers):
            y = (height - layer.height) // 2 + offsets[index]
            canvas.paste(layer, (x, y), layer)
            x += layer.width + (gaps[index] if index < len(gaps) else 0)
        return _crop_to_ink(canvas, paper)


def _crop_to_ink(image: Image.Image, paper: tuple[int, int, int], margin: float = 0.12) -> Image.Image:
    """Cut to the writing plus a margin, like the IAM line crops (bounding box +-10 px)."""
    grey = np.asarray(image.convert("L"), dtype=np.int16)
    dark = grey < max(60, int(np.mean(paper)) - 45)
    rows, columns = np.flatnonzero(dark.any(axis=1)), np.flatnonzero(dark.any(axis=0))
    if not rows.size or not columns.size:
        return image
    pad = max(3, round((rows[-1] - rows[0] + 1) * margin))
    return image.crop((
        max(0, int(columns[0]) - pad), max(0, int(rows[0]) - pad),
        min(image.width, int(columns[-1]) + 1 + pad), min(image.height, int(rows[-1]) + 1 + pad),
    ))


def generate_line(index: int, renderer: HandwritingRenderer, seed: int = 0) -> SyntheticLine:
    """The ``index``-th synthetic line for ``seed``: the same index always gives the same line."""
    rng = random.Random((seed, index).__hash__())
    text = random_text(rng)
    return SyntheticLine(image=renderer.render(text, rng), text=text)
