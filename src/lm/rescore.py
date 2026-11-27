"""Pick one hypothesis out of an n-best list with a word language model.

One scoring rule is shared by every caller (IAM validation, school_notebooks,
real pages, and the B2 autocorrect engine), so a weight tuned in one place
means the same thing everywhere::

    total = ocr_log_prob + lambda * lm_log_prob + beta * lm_tokens

``ocr_log_prob`` is the beam's summed token log-probability as
``TrOCRInference.predict_nbest`` reports it (``log_prob``); ``lm_log_prob`` is
the natural-log probability of the line's LM tokens; ``lm_tokens`` is the token
count, whose weight ``beta`` offsets the LM's bias towards short lines.

``lambda = 0`` with ``beta = 0`` returns the beam's own top-1, so a caller can
always ask for "no rescoring" with the same code path.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from src.lm.ngram import tokenize


@dataclass(frozen=True)
class RescoreWeights:
    """Tuned rescoring weights, and the LM mixture weight they were tuned with.

    ``mix`` is the weight of the *first* language model when two are
    interpolated (see ``MixtureLM``); it is carried here only so a tuned
    configuration can be stored and reapplied as one object.
    """

    lam: float = 0.0
    beta: float = 0.0
    mix: float = 1.0

    @classmethod
    def from_summary(cls, params: Mapping[str, float]) -> "RescoreWeights":
        """Build from a ``scripts/rescore_nbest.py`` summary's ``params`` dict."""
        return cls(lam=float(params["lambda"]), beta=float(params["beta"]), mix=float(params.get("mix", 1.0)))

    def as_dict(self) -> dict[str, float]:
        return {"lambda": self.lam, "beta": self.beta, "mix": self.mix}

    @property
    def rescores(self) -> bool:
        """False when the weights leave the beam's top-1 untouched."""
        return self.lam != 0.0 or self.beta != 0.0


def dedupe(hypotheses: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Drop repeated texts, keeping each text's best OCR log-probability.

    Beam search can return the same string from two tokenizations; counting it
    twice would not change the argmax but does change what "8 hypotheses"
    means in a report.
    """
    best: dict[str, dict[str, object]] = {}
    for hypothesis in hypotheses:
        text = str(hypothesis["text"])
        kept = best.get(text)
        if kept is None or float(hypothesis["log_prob"]) > float(kept["log_prob"]):
            best[text] = dict(hypothesis)
    return list(best.values())


def total_score(hypothesis: Mapping[str, object], lm: object, weights: RescoreWeights) -> float:
    """The combined OCR + LM score of one hypothesis."""
    tokens = tokenize(str(hypothesis["text"]))
    lm_log_prob = float(lm.token_log_probs(tokens).sum()) if weights.lam and tokens else 0.0
    return float(hypothesis["log_prob"]) + weights.lam * lm_log_prob + weights.beta * len(tokens)


def pick_index(hypotheses: Sequence[Mapping[str, object]], lm: object, weights: RescoreWeights) -> int:
    """Index of the highest-scoring hypothesis; ties keep the earlier (better) beam."""
    if not hypotheses:
        raise ValueError("An n-best list cannot be empty.")
    if not weights.rescores:
        return 0
    scores = [total_score(hypothesis, lm, weights) for hypothesis in hypotheses]
    return max(range(len(scores)), key=lambda index: (scores[index], -index))


def pick_text(hypotheses: Sequence[Mapping[str, object]], lm: object, weights: RescoreWeights) -> str:
    return str(hypotheses[pick_index(hypotheses, lm, weights)]["text"])


def rescore_lines(
    nbest_lists: Sequence[Sequence[Mapping[str, object]]],
    lm: object,
    weights: RescoreWeights,
) -> list[str]:
    """One chosen line per n-best list, in order."""
    return [pick_text(hypotheses, lm, weights) for hypotheses in nbest_lists]


def load_lms(directories: Sequence[object], mix: float = 1.0):
    """One ``NGramLM``, or two interpolated as ``MixtureLM`` with ``mix`` on the first."""
    from src.lm.ngram import MixtureLM, NGramLM

    models = [NGramLM(directory) for directory in directories]
    if not models:
        raise ValueError("Give at least one LM directory.")
    if len(models) == 1:
        return models[0]
    if len(models) > 2:
        raise ValueError("At most two LMs can be interpolated.")
    return MixtureLM(models, [mix, 1.0 - mix])
