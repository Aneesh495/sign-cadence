"""A closed, supervised phrase table for a local annotation project.

Each training clip may supply a whole caption per locale. The decoder finds a
segmentation of recognized tokens into those phrases. Unknown or disputed
phrases are reported explicitly, without borrowing a translation from a
different locale. It never invents word-to-word alignments.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from .language import LOCALES
from .captions import clean
from .errors import require


@dataclass(frozen=True)
class Reading:
    text: str
    reasons: tuple
    pieces: tuple


def validate_targets(targets):
    require(
        isinstance(targets, dict) and set(targets) <= set(LOCALES),
        "translation",
        "Unknown target locale.",
    )
    for value in targets.values():
        require(clean(value) == value, "translation", "Invalid target caption.")


def fit(pairs):
    counts = defaultdict(Counter)
    for symbols, targets in pairs:
        validate_targets(targets)
        for locale, text in targets.items():
            counts[locale, tuple(symbols)][text] += 1
    return [
        {"locale": locale, "tokens": list(sequence), "counts": dict(choices)}
        for (locale, sequence), choices in sorted(counts.items())
    ]


def decode(symbols, locale, table):
    require(locale in LOCALES, "locale", "Unsupported target locale.")
    if not symbols:
        return Reading("", ("unsupported-sequence",), ())
    indexed = defaultdict(list)
    for row in table:
        if row["locale"] != locale:
            continue
        tokens = tuple(row["tokens"])
        require(tokens and len(tokens) <= 64, "translation", "Invalid phrase.")
        indexed[tokens[0]].append((tokens, row["counts"]))
    # Dynamic programming minimizes uncovered symbols, ambiguity, then number of joins.
    paths = [None] * (len(symbols) + 1)
    paths[-1] = ((0, 0, 0), ())
    for i in reversed(range(len(symbols))):
        seq = tuple(symbols[i:])
        cost, pieces = paths[i + 1]
        options = [((cost[0] + 1, cost[1], cost[2] + 1), ((i, i + 1, "", "unknown"), *pieces))]
        for phrase, counts in indexed[seq[0]]:
            if seq[: len(phrase)] != phrase:
                continue
            j = i + len(phrase)
            cost, pieces = paths[j]
            choices = sorted(counts, key=lambda c: (-counts[c], c))
            ambiguous = len(choices) > 1
            options.append(
                (
                    (cost[0], cost[1] + ambiguous, cost[2] + 1),
                    ((i, j, choices[0], "disputed" if ambiguous else "known"), *pieces),
                )
            )
        paths[i] = min(options)
    cost, pieces = paths[0]
    reasons = []
    if cost[0]:
        reasons.append("unsupported-vocabulary")
    if cost[1]:
        reasons.append("ambiguous-translation")
    if len(pieces) > 1:
        reasons.append("composed-phrases")
    text = " ".join(piece[2] or "…" for piece in pieces)
    return Reading(text, tuple(reasons), pieces)
