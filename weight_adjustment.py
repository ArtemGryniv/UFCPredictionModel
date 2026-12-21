"""Experimental matchup adjustment. No live prediction path calls this module."""
import math
import re

from scipy.special import expit, logit


DIVISIONS = [
    "strawweight", "flyweight", "bantamweight", "featherweight", "lightweight",
    "welterweight", "middleweight", "light heavyweight", "heavyweight",
]
LABEL = re.compile(
    r"(?:(?:ufc(?: interim)?|(?:ultimate japan|ultimate fighter|road to ufc|tuf nations|ufc \d+)\b.*?) )?"
    r"(?P<women>women's )?(?P<name>light heavyweight|\w+weight)"
    r"(?: tournament)?(?: title)?(?: ?bout)?"
)


def division(label):
    """Parse a standard division or a UFCStats bout label, preserving the ladder."""
    if not isinstance(label, str):
        return None
    label = " ".join(label.lower().split())
    if "super heavyweight" in label:
        return None

    match = LABEL.fullmatch(label)
    if not match or match["name"] not in DIVISIONS:
        return None

    index = DIVISIONS.index(match["name"])
    women = bool(match["women"])
    if (women and index > 3) or (not women and index == 0):
        return None
    return women, index


def division_gap(first, second):
    a, b = division(first), division(second)
    if a is None or b is None or a[0] != b[0]:
        return None
    return a[1] - b[1]


def adjust_probability(probability, first, second, *, strength=0.0, threshold=2):
    """Return fighter A's probability. Positive strength is an explicit assumption."""
    if not 0 <= probability <= 1:
        raise ValueError("Expected a probability between zero and one.")
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("Strength must be finite and nonnegative.")
    if threshold not in (2, 3):
        raise ValueError("Choose a threshold of two or three divisions.")

    gap = division_gap(first, second)
    if gap is None or abs(gap) < threshold or not strength or probability in (0, 1):
        return probability

    steps = abs(gap) - threshold + 1
    shift = math.copysign(strength * steps ** 2, gap)
    return float(expit(logit(probability) + shift))
