"""Manual division adjustment for hypothetical matchups, separate from the fitted model."""
import math
import re

from scipy.special import expit, logit


# Assumptions for the live simulator, never fitted or applied during evaluation.
STRENGTH = 2.0  # Upper limit on the absolute log-odds shift.
HALF_STRENGTH_STEPS = 3
THRESHOLD = 2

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


def latest_divisions(bouts):
    """Use only standard divisions in the already cutoff-filtered serving batch."""
    latest = {}
    columns = ["fighter_id", "event_date", "weight_class"]
    for fighter, day, label in bouts[columns].itertuples(index=False, name=None):
        parsed = division(label)
        if parsed is None:
            continue
        women, index = parsed
        name = ("Women's " if women else "") + DIVISIONS[index].title()
        previous = latest.get(fighter)
        if previous is None or day > previous[0]:
            latest[fighter] = (day, name)
        elif day == previous[0] and name != previous[1]:
            # Multiple different divisions on the same date have no reliable order.
            latest[fighter] = (day, None)
    return {fighter: (name, day.date().isoformat()) for fighter, (day, name) in latest.items() if name}


def log_odds_shift(gap, strength, threshold):
    if gap is None or abs(gap) < threshold or strength == 0:
        return 0.0
    steps = abs(gap) - threshold + 1
    fraction = steps**2 / (HALF_STRENGTH_STEPS**2 + steps**2)
    return math.copysign(strength * fraction, gap)


def adjust_probability(probability, first, second, *, strength=0.0, threshold=THRESHOLD):
    """Return fighter A's probability. Positive strength is an explicit assumption."""
    if not 0 <= probability <= 1:
        raise ValueError("Expected a probability between zero and one.")
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("Strength must be finite and nonnegative.")
    if threshold not in (2, 3):
        raise ValueError("Choose a threshold of two or three divisions.")

    gap = division_gap(first, second)
    shift = log_odds_shift(gap, strength, threshold)
    if not shift or probability in (0, 1):
        return probability
    return float(expit(logit(probability) + shift))


def adjust_matchup(probability, first, second):
    """Return the displayed A probability and an auditable, signed manual effect."""
    gap = division_gap(first, second)
    adjusted = adjust_probability(probability, first, second, strength=STRENGTH, threshold=THRESHOLD)
    shift = log_odds_shift(gap, STRENGTH, THRESHOLD)
    if division(first) is None or division(second) is None:
        reason = "unknown"
    elif gap is None:
        reason = "incompatible"
    elif not shift:
        reason = "below_threshold"
    elif probability in (0, 1):
        reason = "boundary"
    else:
        reason = "applied"

    return adjusted, {
        "applied": reason == "applied",
        "reason": reason,
        "division_gap": gap,
        "log_odds_shift": shift if reason == "applied" else 0.0,
        "strength": STRENGTH,
        "threshold": THRESHOLD,
    }
