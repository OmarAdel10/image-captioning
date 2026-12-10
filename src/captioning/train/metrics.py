"""Caption BLEU and perplexity metrics."""

from __future__ import annotations

import math

from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu, sentence_bleu

_SMOOTHING = SmoothingFunction().method1
_WEIGHTS = {
    "bleu1": (1.0, 0.0, 0.0, 0.0),
    "bleu2": (0.5, 0.5, 0.0, 0.0),
    "bleu3": (1 / 3, 1 / 3, 1 / 3, 0.0),
    "bleu4": (0.25, 0.25, 0.25, 0.25),
}


def corpus_bleu_scores(
    hypotheses: list[list[str]], references: list[list[list[str]]]
) -> dict[str, float]:
    """Corpus BLEU-1..4 with method-1 smoothing."""
    if not hypotheses:
        return {name: 0.0 for name in _WEIGHTS}
    return {
        name: float(
            corpus_bleu(
                references,
                hypotheses,
                weights=weights,
                smoothing_function=_SMOOTHING,
            )
        )
        for name, weights in _WEIGHTS.items()
    }


def sentence_bleu4(hypothesis: list[str], references: list[list[str]]) -> float:
    return float(
        sentence_bleu(
            references,
            hypothesis,
            weights=_WEIGHTS["bleu4"],
            smoothing_function=_SMOOTHING,
        )
    )


def perplexity(loss: float) -> float:
    return float(math.exp(min(loss, 50.0)))
