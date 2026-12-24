import re

_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL = re.compile(r"https?://\S+|www\.\S+")
_CITE = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]|\[(?:doc|source|ref)[_\s-]?\w+\]", re.I)


def to_speech(text: str) -> str:
    t = _MD_LINK.sub(r"\1", text)
    t = _URL.sub("", t)
    t = _CITE.sub("", t)
    t = re.sub(r"[*_`#>|~]+", "", t)
    lines = []
    for ln in t.splitlines():
        ln = re.sub(r"^\s*(?:[-•]\s+|\d+[.)]\s+)", "", ln).strip()
        if not ln:
            continue
        if ln[-1] not in ".!?।:":
            ln += "."
        lines.append(ln)
    return re.sub(r"\s{2,}", " ", " ".join(lines)).strip()