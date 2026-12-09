"""Shared name normalisation used by entity resolution and by the extraction scorer."""
import re

VERSION_SUFFIX = re.compile(r"\s+(v|version\s+)?\d+(\.\d+)+$", re.I)
CODE_RE = re.compile(r"^[a-z]{2,}-\d+$")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def strip(label: str, s: str) -> str:
    """Cosmetic normalisation: articles, trailing punctuation, 'team'/'department' suffix, policy version."""
    s = norm(s)
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = re.sub(r"[\s.;:,]+$", "", s)
    if label == "Team":
        s = re.sub(r"\s+team$", "", s)
    if label == "Department":
        s = re.sub(r"\s+department$", "", s)
    if label == "Policy":
        s = VERSION_SUFFIX.sub("", s)
    if label in ("Requirement", "Risk"):
        s = re.sub(r"^to\s+", "", s)
    return s


def is_code(s: str) -> bool:
    return bool(CODE_RE.match(norm(s)))


def version_tuple(v: str | None) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v or "")) or (0,)
