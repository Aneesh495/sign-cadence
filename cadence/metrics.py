"""Small edit alignment with explicit substitutions, insertions and deletions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Edit:
    expected: int | None
    observed: int | None
    kind: str


def align(expected, observed):
    rows = len(expected) + 1
    cols = len(observed) + 1
    distance = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        distance[i][0] = i
    for j in range(cols):
        distance[0][j] = j
    for i, a in enumerate(expected, 1):
        for j, b in enumerate(observed, 1):
            distance[i][j] = min(
                distance[i - 1][j - 1] + (a != b), distance[i][j - 1] + 1, distance[i - 1][j] + 1
            )
    path = []
    i, j = rows - 1, cols - 1
    while i or j:
        if (
            i
            and j
            and distance[i][j] == distance[i - 1][j - 1] + (expected[i - 1] != observed[j - 1])
        ):
            i -= 1
            j -= 1
            path.append(Edit(i, j, "match" if expected[i] == observed[j] else "substitution"))
        elif i and distance[i][j] == distance[i - 1][j] + 1:
            i -= 1
            path.append(Edit(i, None, "deletion"))
        else:
            j -= 1
            path.append(Edit(None, j, "insertion"))
    return path[::-1]


def changes(previous, current):
    """Count retracted tokens. Appending a new token is a partial update, not a revision."""
    matched = 0
    for a, b in zip(previous, current):
        if a != b:
            break
        matched += 1
    return len(previous) - matched


def summarize(rows):
    count = sum(len(row["target"]) for row in rows)
    errors = sum(row["errors"] for row in rows)
    matched = [d for row in rows for d in row["boundary_ms"]]
    return {
        "clips": len(rows),
        "signs": count,
        "errors": errors,
        "sign_error": round(errors / count, 6),
        "exact": sum(row["errors"] == 0 for row in rows),
        "revisions": sum(row["retractions"] for row in rows),
        "updates": sum(row["updates"] for row in rows),
        "mean_confidence": round(sum(row["confidence"] for row in rows) / len(rows), 6),
        "boundary_mae_ms": round(sum(matched) / len(matched), 2) if matched else None,
    }
