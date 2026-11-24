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
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.data.blocklist import (
    blocked_phrases, blocked_substrings, blocked_words, contains_blocked, contains_blocked_phrase, phrases, tokenize,
)

FONTS_DIR = Path(__file__).resolve().parents[2] / "data" / "external" / "fonts"

# --- Vocabulary -------------------------------------------------------------
# Written for this project, never from IAM or LOB (hard rule 5), and filtered
# at import against ``src.data.blocklist`` so no benchmark word can be written
# into training data (hard rule 8). The first version of these lists was drawn
# from the user's own pages and leaked "Aditya", "Kiran", "microsporangium",
# "geitonogamy", "xenogamy", "aniridia", "glaucoma" and the stem "swordsguy"
# out of `akdswordsguy`; those are gone and the filter keeps them out.

_INDIAN_GIVEN_NAMES = (
    "Tanmay", "Ishita", "Aarav", "Ananya", "Anjali", "Arjun", "Divya", "Gokul", "Harini", "Ishaan", "Kavya",
    "Lakshmi", "Meera", "Nithya", "Pranav", "Priya", "Rahul", "Rohit", "Sanjay", "Saranya",
    "Shreya", "Sneha", "Sreelakshmi", "Varun", "Vishnu", "Abhinav", "Deepak", "Keerthana", "Manoj", "Nandini",
    "Devika", "Athira", "Amrita", "Hari", "Jyothi", "Neeraj", "Parvathy", "Rajesh", "Swathi", "Vaishnavi",
)
_INDIAN_SURNAMES = (
    "Agarwal", "Naidu", "Nair", "Menon", "Pillai", "Iyer", "Sharma", "Verma", "Reddy", "Rao", "Gupta",
    "Patel", "Singh", "Chandran", "Krishnan", "Dattingal", "Thomas", "Mathew", "Kurian", "Varghese",
    "Prasad", "Bhat", "Shetty", "Kulkarni", "Desai", "Mukherjee", "Banerjee", "Das", "Bose", "Choudhary",
)
_OTHER_GIVEN_NAMES = (
    "Alice", "Bruno", "Chen", "Mateo", "Elena", "Farah", "Grace", "Hiroshi", "Ingrid", "James",
    "Karim", "Lucia", "Marco", "Nadia", "Olumide", "Peter", "Qasim", "Rosa", "Sofia", "Tomas",
)
_OTHER_SURNAMES = (
    "Andersen", "Baptiste", "Costa", "Dubois", "Eriksson", "Fontaine", "Garcia", "Haddad", "Ivanov", "Jensen",
    "Kowalski", "Lindqvist", "Moreau", "Nakamura", "Okafor", "Petrov", "Rossi", "Silva", "Tanaka", "Weber",
)
_USERNAME_STEMS = (
    "quietbadger", "nightowl", "mossfox", "pixelpusher", "shadowfox", "bytehawk", "stormrider", "quietriver",
    "moonlark", "zerocool", "ironleaf", "glasswing", "redpanda", "silverfern", "tinlantern", "starfall",
)
# Handles are built as prefix + stem + suffix; every combination is checked
# against the blocklist as a substring, both ways round.
_USERNAME_PREFIXES = ("mr", "dr", "its", "the")
USERNAME_SUFFIXES = ("", "", "_", "007", "99", "2k4", "_dev", "x", "21", "_official")
# Technical vocabulary of the same subjects as the user's pages (biology,
# medicine, engineering) but **not the words those pages use**: the terms that
# appeared there are blocked, and these replace them.
_TECHNICAL_WORDS = (
    "nephron", "alveolus", "ribosome", "hydrolysis", "binucleate", "diffraction", "isotope",
    "myocardium", "gametophyte", "sporophyte", "chasmogamous", "cleistogamous", "parthenocarpy", "endosperm",
    "cerebellum", "trabeculectomy", "keratoconus", "voltmeter", "retinopathy", "anastomosis", "phagocytosis",
    "mitochondria", "chloroplast", "cytokinesis", "osmoregulation", "transpiration", "photolysis",
    "eigenvector", "orthogonal", "asymptotic", "stoichiometry", "thermocouple", "piezoelectric",
    "semiconductor", "amplitude", "capacitance", "impedance", "entropy", "enthalpy", "catalysis",
)
_COMMON_WORDS = (
    "the", "a", "of", "and", "to", "in", "is", "are", "was", "for", "with", "that", "this", "it",
    "can", "will", "must", "should", "between", "through", "after", "before", "because", "when",
)
# Frames put these where a sentence needs a thing, so the text stays readable
# English instead of a run of function words.
_CONTENT_WORDS = (
    "plant", "cell", "water", "energy", "system", "process", "result", "value", "number", "point",
    "note", "page", "chapter", "figure", "table", "example", "question", "answer", "class", "test",
    "flower", "leaf", "root", "seed", "muscle", "nerve", "blood", "bone", "rotor", "signal",
    "engine", "sample", "diagram", "reaction", "solution", "mixture", "pressure", "current", "force", "report",
)
_SENTENCE_FRAMES = (
    # Everyday sentences a real page carries, with the words IAM never shows:
    # personal names, usernames and technical vocabulary.
    #
    # Nothing here may be copied from a benchmark page. "Say my name",
    # "I am {name} of {dept}" and "Conditions for {tech} :-" were, from the
    # user's `name` and `bio2` pages, and have been removed; the phrase filter
    # below keeps that kind of thing out from now on.
    "I am {name}",
    "my name is {name}",
    "My name is {name} and my username is {user}",
    "Hi {name}, my handle is {user}.",
    "Dear {name},",
    "Dear {name}, thank you for your note.",
    "Dear {name}, I am sorry I missed the class.",
    "Please contact {name} at {user}",
    "{user} is my username",
    "Name: {name}",
    "Roll no {number}, {name}, {dept}",
    "Submitted by {name}, {dept}",
    "Please sign here: {name}",
    "{name} wrote about {tech} today",
    "{name} and {other} share the same {word}.",
    "The teacher asked {name} to explain {tech}.",
    "Ask {name} for the {word} notes from Friday.",
    "{tech} is explained on page {number}",
    "Chapter {number}: {tech} and the {word}",
    "The {tech} of a {word} is called {word2}.",
    "{tech} and {tech2} are not the same thing",
    "Note: {tech} is not the same as {tech2}.",
    "{tech} happens when the {word} is removed.",
    "Write a note about {tech} in your {word}.",
    "Remember to label the {word} in the diagram.",
    "I could not finish the {word} before the test.",
    "Write a short note on {tech} before page {number}.",
    "This {word} shows {tech} clearly.",
    "My {word} is due on Monday, {name}.",
)
# A line of unrelated words, kept rare: real pages are sentences, and a model
# fed word salad learns a language model that does not match them.
WORD_RUN_SHARE = 0.08
# Words this long are not repeated inside one line; "the" or "of" twice is
# ordinary English, "process cell retinopathy process" is a generator fault.
REPEAT_WORD_LENGTH = 4

# "Class XII" is left out: the cursive fonts draw the roman numeral as a pair
# of loops that nobody would transcribe as "XII", so the label would not match
# the picture.
_DEPARTMENTS = ("ECE", "EEE", "MBBS", "B.Tech", "Biology", "Physics", "Commerce")


# --- Blocklist filter (hard rule 8) -----------------------------------------
# The lists above are written to avoid the benchmarks, and this filter enforces
# it: if a benchmark ever grows a word one of them uses, the entry disappears
# from training data instead of quietly leaking into it.

SLOT = re.compile(r"\{[a-z0-9]+\}")


def _permitted(words: tuple[str, ...]) -> tuple[str, ...]:
    blocked = blocked_words()
    return tuple(word for word in words if not (tokenize(word) & blocked))


def _permitted_handles(stems: tuple[str, ...]) -> tuple[str, ...]:
    """Usernames are matched as substrings: ``swordsguy`` hides in ``akdswordsguy``."""
    return tuple(stem for stem in stems if not blocked_substrings(stem))


def _permitted_frames(frames: tuple[str, ...]) -> tuple[str, ...]:
    """Drop a frame that uses a benchmark word, or repeats a benchmark phrase.

    Slots break a phrase, so each literal run between them is checked on its
    own: that is what catches a frame lifted whole from a page, such as
    "Say my name".
    """
    words, sequences = blocked_words(), blocked_phrases()
    kept = []
    for frame in frames:
        literals = SLOT.split(frame)
        if tokenize(" ".join(literals)) & words:
            continue
        if any(phrases(literal) & sequences for literal in literals):
            continue
        kept.append(frame)
    return tuple(kept)


INDIAN_GIVEN_NAMES = _permitted(_INDIAN_GIVEN_NAMES)
INDIAN_SURNAMES = _permitted(_INDIAN_SURNAMES)
OTHER_GIVEN_NAMES = _permitted(_OTHER_GIVEN_NAMES)
OTHER_SURNAMES = _permitted(_OTHER_SURNAMES)
USERNAME_STEMS = _permitted_handles(_USERNAME_STEMS)
USERNAME_PREFIXES = _permitted_handles(_USERNAME_PREFIXES)
TECHNICAL_WORDS = _permitted(_TECHNICAL_WORDS)
COMMON_WORDS = _permitted(_COMMON_WORDS)
CONTENT_WORDS = _permitted(_CONTENT_WORDS)
DEPARTMENTS = _permitted(_DEPARTMENTS)
SENTENCE_FRAMES = _permitted_frames(_SENTENCE_FRAMES)

for _label, _pool in (
    ("Indian given names", INDIAN_GIVEN_NAMES), ("Indian surnames", INDIAN_SURNAMES),
    ("other given names", OTHER_GIVEN_NAMES), ("other surnames", OTHER_SURNAMES),
    ("username stems", USERNAME_STEMS), ("technical words", TECHNICAL_WORDS),
    ("common words", COMMON_WORDS), ("content words", CONTENT_WORDS),
    ("departments", DEPARTMENTS), ("sentence frames", SENTENCE_FRAMES),
):
    if len(_pool) < 2:
        raise ValueError(
            f"The benchmark blocklist emptied the synthetic {_label} pool. Add fresh entries that none of "
            "the benchmark transcripts use (see src/data/blocklist.py)."
        )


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
        stem = rng.choice(USERNAME_PREFIXES) + stem
    handle = stem + rng.choice(USERNAME_SUFFIXES)
    # Joining parts can spell out a benchmark word across the seam.
    return handle if not blocked_substrings(handle) else stem


STRIP = ".,;:!?\"'()-"


def has_repeated_word(text: str) -> bool:
    """True when a word of at least ``REPEAT_WORD_LENGTH`` letters appears twice in the line."""
    words = [word.strip(STRIP).lower() for word in text.split()]
    long_words = [word for word in words if len(word) >= REPEAT_WORD_LENGTH]
    return len(long_words) != len(set(long_words))


def _draft(rng: random.Random) -> str:
    if rng.random() < WORD_RUN_SHARE:
        words = rng.sample(CONTENT_WORDS + TECHNICAL_WORDS, rng.randint(3, 6))
        words += rng.sample(COMMON_WORDS, rng.randint(1, 3))
        rng.shuffle(words)
        words[0] = words[0].capitalize()
        return " ".join(words) + rng.choice((".", "", "", ":-"))
    technical = rng.sample(TECHNICAL_WORDS, 2)
    common = rng.sample(CONTENT_WORDS, 2)
    return rng.choice(SENTENCE_FRAMES).format(
        name=_name(rng), other=_name(rng), user=_username(rng),
        tech=technical[0], tech2=technical[1],
        word=common[0], word2=common[1], dept=rng.choice(DEPARTMENTS), number=rng.randint(1, 350),
    )


def random_text(rng: random.Random) -> str:
    """One line of text: mostly a natural sentence frame, occasionally a short word run.

    A draft that repeats a long word is redrawn. The slots are filled
    independently, so now and then two of them land on the same word, and a
    line like "process cell retinopathy process" is a generator fault rather
    than anything a page would show.
    """
    for _ in range(16):
        text = _draft(rng)
        if not has_repeated_word(text) and not contains_blocked(text) and not contains_blocked_phrase(text):
            return text
    # Nothing acceptable came out: fall back to a line too short to hold a
    # three-word sequence at all, from pools the blocklist has already cleaned.
    return f"{rng.choice(TECHNICAL_WORDS)} {rng.choice(CONTENT_WORDS)}"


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
