"""One place for every colour and font the app uses.

The highlight colours are the product's vocabulary, so they are defined once
and named after what they mean, not after the colour. Three of them carry the
three correction passes (FINAL_APP_SPEC section 4):

* ``doubtful``  - yellow  - the OCR is unsure what the word says (B1).
* ``spelling``  - purple  - the writer probably misspelled it (tracked change).
* ``grammar``   - blue    - probably the wrong word of a confusable pair.

``suggested`` is B2: the OCR is unsure *and* has a replacement to offer, so it
is the doubtful case with a proposal attached and is drawn as an underline on
top of the yellow rather than as a fourth colour. ``edited`` is grey: the user
has settled the word and it needs no further attention.

Each highlight is a background plus a darker foreground of the same hue, so it
survives greyscale printing and does not rely on hue alone - the yellow and the
blue are otherwise indistinguishable to a red-green colour-blind reader.
"""

from __future__ import annotations

from dataclasses import dataclass

# The draft is read for minutes at a time, so the page is near-white rather
# than pure white and the text is near-black rather than pure black.
INK = "#1b1b1f"
PAPER = "#fbfbfd"
MUTED = "#6a6a76"
HAIRLINE = "#e2e2e9"
ACCENT = "#2f5fd0"  # the one primary action
ACCENT_TEXT = "#ffffff"
WARNING = "#9a5b00"


@dataclass(frozen=True)
class Highlight:
    """How one kind of flagged word is drawn."""

    name: str
    background: str
    foreground: str
    label: str  # what it means, in the legend and the tooltip
    underline: bool = False


HIGHLIGHTS: tuple[Highlight, ...] = (
    Highlight("doubtful", "#fff2a8", "#6b5300", "Unsure of this word"),
    Highlight("suggested", "#fff2a8", "#1f5c33", "Unsure - a replacement is offered", underline=True),
    Highlight("spelling", "#ead9ff", "#4b2a7b", "Possible spelling mistake"),
    Highlight("grammar", "#d6e8ff", "#1c3f6e", "Possibly the wrong word"),
    Highlight("edited", "#ececf1", "#55555f", "You have settled this word"),
)

BY_NAME: dict[str, Highlight] = {item.name: item for item in HIGHLIGHTS}

# The word the keyboard is currently on, drawn as a ring so it reads on top of
# any of the five backgrounds.
CURRENT_OUTLINE = "#2f5fd0"

# A line whose box moved but which has not been read again. Its text is the old
# reading and must not be mistaken for the new one, so it is greyed and italic.
STALE_INK = "#9a9aa6"

# The three the legend shows. B2's underline and the settled grey are not in it:
# one explains itself once clicked, and the other means "nothing to do".
LEGEND = ("doubtful", "spelling", "grammar")

DRAFT_FONT_FAMILIES = ("Georgia", "Cambria", "Charter", "serif")
DRAFT_FONT_POINT_SIZE = 14
UI_FONT_FAMILIES = ("Segoe UI Variable", "Segoe UI", "Inter", "sans-serif")


def stylesheet() -> str:
    """The application-wide QSS. Widget-specific rules live with their widget."""
    ui_font = ", ".join(f'"{name}"' for name in UI_FONT_FAMILIES)
    return f"""
    QWidget {{
        background: {PAPER};
        color: {INK};
        font-family: {ui_font};
        font-size: 10pt;
    }}
    QLabel[role="title"] {{ font-size: 17pt; font-weight: 600; }}
    QLabel[role="hint"]  {{ color: {MUTED}; }}
    QLabel[role="warning"] {{ color: {WARNING}; }}
    QPushButton {{
        background: #ffffff;
        border: 1px solid {HAIRLINE};
        border-radius: 7px;
        padding: 7px 15px;
    }}
    QPushButton:hover    {{ border-color: #c8c8d4; }}
    QPushButton:disabled {{ color: {MUTED}; background: #f4f4f7; }}
    QPushButton[role="primary"] {{
        background: {ACCENT};
        color: {ACCENT_TEXT};
        border: none;
        padding: 11px 26px;
        font-size: 11pt;
        font-weight: 600;
    }}
    QPushButton[role="primary"]:hover    {{ background: #2850b4; }}
    QPushButton[role="primary"]:disabled {{ background: #a8b8e0; }}
    QToolTip {{
        background: #2b2b33;
        color: #ffffff;
        border: none;
        padding: 5px 8px;
    }}
    """
