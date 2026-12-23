"""Shared pieces: file loading, quote checking and answer validation. Standard library only."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUOTES = ("who", "activity", "time")
FIELDS = ("on",) + QUOTES
WRAPPERS = ("“”", "‘’", '""', "''")


def load_paragraphs(name):
    """Return {id: paragraph} for 'development' or 'unseen'."""
    items = json.loads((ROOT / "data" / f"{name}.json").read_text(encoding="utf-8"))
    return {item["id"]: item for item in items}


def load_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def quote_status(quote, text):
    """Return 'missing', 'found' or 'not_found' for one model quote.

    One pair of surrounding quotation marks is ignored. Case and spacing may
    differ from the paragraph. Every other character has to match.
    """
    quote = quote.strip()
    for left, right in WRAPPERS:
        if len(quote) > 1 and quote[0] == left and quote[-1] == right:
            quote = quote[1:-1].strip()
            break
    if not quote:
        return "missing"
    pattern = r"\s+".join(map(re.escape, quote.split()))
    return "found" if re.search(pattern, text, re.IGNORECASE) else "not_found"


def count_words(text):
    return len(re.findall(r"[a-z0-9]+(?:[’'-][a-z0-9]+)*", text, re.IGNORECASE))


def is_valid_answer(answer):
    return (
        isinstance(answer, dict)
        and set(answer) == set(FIELDS)
        and isinstance(answer["on"], bool)
        and all(isinstance(answer[field], str) for field in QUOTES)
    )
