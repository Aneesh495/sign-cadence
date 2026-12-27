"""Blind meaning review for approved local examples.

The operator keeps the mapping and reference answers private. Each reviewer gets
only a randomized clip handle, translated text and the checks to complete.
"""

from dataclasses import dataclass
import secrets
from collections import Counter
from .errors import require
from .io import sha, encode
from .captions import clean
from .language import LOCALES

CHECKS = ("meaning", "referent", "negation", "fingerspelling", "facial-grammar", "direction")
OUTCOMES = ("correct", "wrong", "uncertain", "not-applicable")


@dataclass(frozen=True)
class Assignment:
    batch: str
    items: tuple
    mapping: dict


def blind(examples):
    require(0 < len(examples) <= 512, "review", "Batch size out of range.")
    batch = secrets.token_hex(16)
    mapping = {}
    items = []
    for example in examples:
        require(
            set(example) == {"clip", "system", "locale", "text", "profile", "style"},
            "review",
            "Invalid review candidate.",
        )
        require(
            example["locale"] in LOCALES
            and example["style"] in ("scripted", "conversation")
            and example["profile"] in ("fluent", "beginner"),
            "review",
            "Unknown review strata.",
        )
        handle = secrets.token_hex(16)
        mapping[handle] = dict(example)
        items.append(
            {
                "handle": handle,
                "locale": example["locale"],
                "text": clean(example["text"]),
                "checks": CHECKS,
            }
        )
    secrets.SystemRandom().shuffle(items)
    return Assignment(batch, tuple(items), mapping)


def adjudicate(assignment, ratings):
    require(len(ratings) >= 2, "review", "Two independent reviews required.")
    expected = set(assignment.mapping)
    reviewers = set()
    scores = Counter()
    for report in ratings:
        require(
            report.get("batch") == assignment.batch and report.get("qualified") is True,
            "review",
            "Batch or qualification mismatch.",
        )
        reviewer = report["reviewer"]
        require(
            isinstance(reviewer, str) and reviewer.strip() and reviewer not in reviewers,
            "review",
            "Duplicate or empty reviewer.",
        )
        reviewers.add(reviewer)
        require(set(report["answers"]) == expected, "review", "Incomplete answer set.")
        for handle, values in report["answers"].items():
            require(
                set(values) == set(CHECKS) and all(v in OUTCOMES for v in values.values()),
                "review",
                "Invalid answer.",
            )
            require(values["meaning"] != "not-applicable", "review", "Meaning must be assessed.")
            for check, value in values.items():
                scores[handle, check, value] += 1
    result = {}
    for handle, example in assignment.mapping.items():
        group = "/".join(example[k] for k in ("system", "profile", "style", "locale"))
        summary = result.setdefault(group, {"clips": 0, "checks": {}})
        summary["clips"] += 1
        for check in CHECKS:
            counts = summary["checks"].setdefault(check, Counter())
            opinions = [x for x in OUTCOMES if scores[handle, check, x]]
            answer = opinions[0] if len(opinions) == 1 else "disagreement"
            counts[answer] += 1
    return {
        "batch": assignment.batch,
        "reviewers": len(reviewers),
        "groups": result,
        "assignment_sha256": sha(encode(assignment.items)),
    }
