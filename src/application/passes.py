"""Build the three correction passes once, from one language model.

B2 auto-correct, the writer-spelling pass and the grammar pass all read the
same WikiText trigram model (``AUTOCORRECT_LM``, which ``SPELLCHECK_LM`` and
``GRAMMAR_LM`` alias) and the first two share one 50k lexicon. Loading that
three times would trebly pay a cost - the lexicon ranks every word in the
model - so this is the one place the app builds them, and the only place that
knows they can share.

All three are optional: without the language model on disk the app still reads
pages, it just stops offering corrections. That is a product decision, not an
oversight - the recogniser is the product and the passes are worth 0.08 WER
points between them (see "post-correction buys little" in IMPROVEMENT_PLAN.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from src.config import AUTOCORRECT_LEXICON_SIZE, AUTOCORRECT_LM, GRAMMAR_ENABLED


@dataclass
class CorrectionPasses:
    """The three passes, any of which may be None."""

    autocorrector: object | None = None
    spellchecker: object | None = None
    grammarchecker: object | None = None
    note: str = ""  # why something is missing, if it is

    @property
    def any_available(self) -> bool:
        return any((self.autocorrector, self.spellchecker, self.grammarchecker))

    def with_user_dictionary(self, words: Iterable[str]) -> "CorrectionPasses":
        """Protect the user's own words in every pass that has a dictionary.

        Called before each page, because a word added while reading page 1 must
        not be queried again on page 2.
        """
        protected = {word.lower() for word in words}
        for pass_ in (self.autocorrector, self.spellchecker):
            if pass_ is not None:
                pass_.user_dictionary = set(protected)
        return self


def language_model_available(path: Path = AUTOCORRECT_LM) -> bool:
    return (path / "meta.json").is_file()


def build_passes(
    lm_path: Path = AUTOCORRECT_LM,
    *,
    user_dictionary: Iterable[str] = (),
    grammar: bool | None = None,
) -> CorrectionPasses:
    """Every pass the installation can offer, sharing one model and one lexicon."""
    if not language_model_available(lm_path):
        return CorrectionPasses(note=f"No language model at {lm_path}; corrections are off.")

    from src.application.autocorrect import Autocorrector
    from src.application.grammar import GrammarChecker
    from src.application.lexicon import Lexicon
    from src.application.spellcheck import SpellChecker
    from src.lm.ngram import NGramLM

    lm = NGramLM(lm_path)
    lexicon = Lexicon(lm, AUTOCORRECT_LEXICON_SIZE)
    enabled = GRAMMAR_ENABLED if grammar is None else grammar
    passes = CorrectionPasses(
        autocorrector=Autocorrector(lm, user_dictionary=user_dictionary, lexicon=lexicon),
        spellchecker=SpellChecker(lm, user_dictionary=user_dictionary, lexicon=lexicon),
        grammarchecker=GrammarChecker(lm) if enabled else None,
    )
    if not enabled:
        passes.note = "The grammar pass is switched off in this build."
    return passes
