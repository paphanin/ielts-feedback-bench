"""Rebuild every table in the README from the saved rows. No key, no network.

    python3 src/score.py                      all README tables
    python3 src/score.py --chart              also redraw assets/unseen-results.svg
    python3 src/score.py --rows FILE --set unseen     score your own run
"""
import argparse
import random
import statistics
from collections import defaultdict

from bench import FIELDS, QUOTES, ROOT, load_paragraphs, load_rows, quote_status

NAMES = {
    "qwen-3.8-27b": "Qwen 3.8 27B",
    "gemma-4-31b": "Gemma 4 31B",
    "qwen-4-35b": "Qwen 4 35B A3B",
    "gpt-oss-120b-medium": "gpt-oss-120b, medium",
    "gpt-oss-120b-low": "gpt-oss-120b, low",
    "gpt-oss-20b-low": "gpt-oss-20b, low",
    "gemma-4-26b": "Gemma 4 26B A4B",
    "qwen-3.8-27b-groq": "Qwen 3.8 27B on Groq",
}
FINALISTS = ("qwen-3.8-27b", "gemma-4-31b", "qwen-4-35b", "gpt-oss-120b-medium")
FIRST_ROUND = ("gemma-4-31b", "gpt-oss-120b-medium", "qwen-3.8-27b", "qwen-4-35b",
               "gpt-oss-20b-low", "gpt-oss-120b-low", "gemma-4-26b")
RESAMPLES = 10_000


def decisions(row, paragraph, checked):
    """Turn one model answer into four yes/no decisions, or None if the call failed.

    Raw: any non-empty string counts as a yes.
    Checked: the quote must also be in the paragraph and the answer on topic.
    """
    answer = row["answer"]
    if answer is None:
        return None
    result = {"on": answer["on"]}
    for field in QUOTES:
        if "withheld_quotes" in row:
            # The text is not published, so the check was run before removing it.
            status = row["withheld_quotes"][field]
            raw = status != "missing"
        else:
            status = quote_status(answer[field], paragraph["text"])
            raw = bool(answer[field])
        result[field] = (answer["on"] and status == "found") if checked else raw
    return result


def evaluate(rows, paragraphs, model, checked=False, runs=(1, 2)):
    """Score one model. A failed call is a wrong answer in the four-way score."""
    final = {}
    for row in rows:
        if row["model"] == model and row["paragraph"] in paragraphs and row["run"] in runs:
            final[row["paragraph"], row["run"]] = row  # a later retry replaces an earlier failure
    out = {
        "attempts": len(final), "correct": 0, "failed": 0, "by_paragraph": defaultdict(list),
        "false": dict.fromkeys(FIELDS, 0), "missed": dict.fromkeys(FIELDS, 0),
        "wrong": [], "decisions": {}, "quotes": 0, "bad_quotes": 0, "rows": list(final.values()),
    }
    for (key, run), row in final.items():
        paragraph = paragraphs[key]
        labels = paragraph["labels"]
        got = decisions(row, paragraph, checked)
        ok = got == labels
        out["correct"] += ok
        out["by_paragraph"][key].append(int(ok))
        if got is None:
            out["failed"] += 1
            continue
        out["decisions"][key, run] = got
        if not ok:
            out["wrong"].append((key, run))
        for field in FIELDS:
            out["false"][field] += got[field] and not labels[field]
            out["missed"][field] += labels[field] and not got[field]
        for field in QUOTES:
            status = (row["withheld_quotes"][field] if "withheld_quotes" in row
                      else quote_status(row["answer"][field], paragraph["text"]))
            out["quotes"] += status != "missing"
            out["bad_quotes"] += status == "not_found"
    return out


def interval(first, second=None, seed=20261223):
    """95% bootstrap interval in percentage points, resampling paragraphs, not runs.

    With a second model, the interval is for the paired difference first - second.
    """
    keys = sorted(first["by_paragraph"])
    values = [statistics.mean(first["by_paragraph"][k]) for k in keys]
    if second is not None:
        values = [v - statistics.mean(second["by_paragraph"][k]) for v, k in zip(values, keys)]
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[int(rng.random() * n)] for _ in range(n)) / n for _ in range(RESAMPLES))
    return 100 * means[int(.025 * RESAMPLES)], 100 * means[int(.975 * RESAMPLES) - 1]


def table(title, header, body):
    print(f"\n### {title}\n")
    print("| " + " | ".join(header) + " |")
    print("| --- |" + " ---: |" * (len(header) - 1))
    for line in body:
        print("| " + " | ".join(map(str, line)) + " |")


def changed(result):
    pairs = [k for k in result["by_paragraph"] if (k, 1) in result["decisions"] and (k, 2) in result["decisions"]]
    return sum(result["decisions"][k, 1] != result["decisions"][k, 2] for k in pairs), len(pairs)


def average(result, field):
    return statistics.mean(row[field] for row in result["rows"])


def main_table(rows, paragraphs, models, title="Unseen paragraphs, revised prompt"):
    body = []
    for model in models:
        raw = evaluate(rows, paragraphs, model)
        checked = evaluate(rows, paragraphs, model, checked=True)
        low, high = interval(checked)
        differ, pairs = changed(checked)
        body.append((NAMES.get(model, model), f"{raw['correct']}/{raw['attempts']}",
                     f"**{checked['correct']}/{checked['attempts']}**", f"{low:.0f}–{high:.0f}%",
                     f"{differ}/{pairs}" if pairs else "–", raw["failed"]))
    table(title,
          ("Model", "All four right", "After quote check", "95% interval", "Decision changed between runs", "Failed calls"), body)


def field_table(rows, paragraphs, models):
    body = []
    for model in models:
        result = evaluate(rows, paragraphs, model, checked=True)
        body.append((NAMES.get(model, model), *(f"{result['false'][f]} / {result['missed'][f]}" for f in FIELDS)))
    table("Errors by judgement, wrongly credited / missed",
          ("Model", "On topic", "Child or family", "Activity", "Reason"), body)


def usage_table(rows, paragraphs, models):
    body = []
    for model in models:
        result = evaluate(rows, paragraphs, model)
        seconds = [row["seconds"] for row in result["rows"]]
        body.append((NAMES.get(model, model), f"{average(result, 'input_tokens'):.0f}", f"{average(result, 'output_tokens'):.0f}",
                     f"${1000 * average(result, 'cost_usd'):.3f}", f"{statistics.median(seconds):.2f} s", f"{max(seconds):.2f} s"))
    table("Tokens, cost and time on unseen paragraphs",
          ("Model", "Input tokens", "Output tokens", "Cost per 1,000 checks", "Median time", "Slowest"), body)


def report():
    dev, unseen = load_paragraphs("development"), load_paragraphs("unseen")
    first = load_rows(ROOT / "results/first-prompt.jsonl")
    revised = load_rows(ROOT / "results/revised-prompt.jsonl")
    groq = load_rows(ROOT / "results/revised-prompt-groq.jsonl")

    main_table(revised, unseen, FINALISTS)

    checked = {m: evaluate(revised, unseen, m, checked=True) for m in FINALISTS}
    body = []
    for other in FINALISTS[1:]:
        gap = 100 * (checked[FINALISTS[0]]["correct"] - checked[other]["correct"]) / 60
        low, high = interval(checked[FINALISTS[0]], checked[other])
        body.append((f"Qwen 3.8 27B minus {NAMES[other]}", f"{gap:+.1f} points", f"{low:+.0f} to {high:+.0f}"))
    table("Paired differences on unseen paragraphs, after quote check", ("Comparison", "Difference", "95% interval"), body)

    field_table(revised, unseen, FINALISTS)

    body = []
    for model in FIRST_ROUND:
        raw = evaluate(first, dev, model)
        after = evaluate(first, dev, model, checked=True)
        body.append((NAMES[model], f"**{raw['correct']}/{raw['attempts']}**", f"{after['correct']}/{after['attempts']}",
                     f"{raw['false']['time']} / {raw['missed']['time']}", f"{raw['bad_quotes']}/{raw['quotes']}"))
    table("Development paragraphs, first prompt",
          ("Model", "All four right", "After quote check", "Reason: wrongly credited / missed", "Quotes not in the text"), body)

    body = []
    for model in FINALISTS:
        a, b = evaluate(first, dev, model, runs=(1,)), evaluate(revised, dev, model, runs=(1,))
        body.append((NAMES[model], f"{a['correct']}/{a['attempts']}", f"{b['correct']}/{b['attempts']}",
                     f"{a['false']['time']} / {a['missed']['time']}", f"{b['false']['time']} / {b['missed']['time']}"))
    table("Development paragraphs, first prompt against revised prompt, one run each",
          ("Model", "First: all four right", "Revised: all four right", "First: reason errors", "Revised: reason errors"), body)

    usage_table(revised, unseen, FINALISTS)

    body = []
    for label, rows, model, runs in (("OpenRouter / CoreWeave, run 1", revised, "qwen-3.8-27b", (1,)),
                                     ("OpenRouter / CoreWeave, run 2", revised, "qwen-3.8-27b", (2,)),
                                     ("Groq, single run", groq, "qwen-3.8-27b-groq", (1,))):
        result = evaluate(rows, unseen, model, runs=runs)
        body.append((label, f"{result['correct']}/{result['attempts']}", f"{result['false']['time']} / {result['missed']['time']}",
                     ", ".join(key for key, _ in result["wrong"])))
    table("Qwen 3.8 27B on two hosts, unseen paragraphs",
          ("Host", "All four right", "Reason: wrongly credited / missed", "Wrong paragraphs"), body)

    print("\n### Other figures quoted in the README\n")
    lengths = [len(p["text"].split()) for p in unseen.values()]
    print(f"- Unseen paragraphs are {min(lengths)}–{max(lengths)} words long.")
    combos = defaultdict(int)
    for p in unseen.values():
        combos[tuple(p["labels"].values())] += 1
    print(f"- Giving every unseen paragraph the most common set of labels would score {max(combos.values())}/30.")
    for name, rows in (("First prompt", first), ("Revised prompt", revised), ("Groq", groq)):
        known = [row["cost_usd"] for row in rows if row["cost_usd"] is not None]
        print(f"- {name}: {len(rows)} calls, " + (f"${sum(known):.4f} reported cost." if known else "cost not recorded."))
    empty = [row for row in first if row["model"] == "qwen-3.8-27b-thinking"]
    print(f"- Qwen 3.8 with default thinking: {len(empty)} calls, output tokens {[r['output_tokens'] for r in empty]}, "
          f"thinking tokens {[r['reasoning_tokens'] for r in empty]}, usable answers {sum(r['answer'] is not None for r in empty)}.")
    serial = statistics.median(r["seconds"] for r in first if r["model"] == "gpt-oss-120b-medium")
    print(f"- gpt-oss-120b, medium: median {serial:.2f} s with one call at a time (first prompt, development paragraphs).")
    for key in ("neighbour", "assertion", "h29"):
        rows = [r for r in (revised if key == "h29" else first) if r["paragraph"] == key and r["answer"]]
        print(f"- {key}: {sum(bool(r['answer']['time']) for r in rows)} of {len(rows)} answers credited a reason that is not there.")
    return checked


def chart(checked):
    """Dot and interval chart, written as plain SVG so it needs no plotting library."""
    left, right, top, step, width = 190, 60, 74, 40, 760
    height = top + step * len(checked) + 52
    x = lambda pct: left + (width - left - right) * (pct - 50) / 50
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
           'font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="14">',
           "<title>Share of unseen checks with all four judgements right</title>",
           "<desc>" + ". ".join(f"{NAMES[m]} {100 * r['correct'] / r['attempts']:.0f}%, interval {interval(r)[0]:.0f} to {interval(r)[1]:.0f}%"
                                for m, r in checked.items()) + ".</desc>",
           f'<rect width="{width}" height="{height}" rx="8" fill="#fcfcfb"/>',
           '<text x="20" y="30" font-size="16" font-weight="600" fill="#0b0b0b">The leading models are too close to separate</text>',
           '<text x="20" y="52" fill="#52514e">All four judgements right, after quote check. 30 unseen paragraphs, two runs each.</text>']
    bottom = top + step * len(checked)
    for tick in range(50, 101, 10):
        out.append(f'<line x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="{top}" y2="{bottom}" stroke="#e1e0d9"/>')
        out.append(f'<text x="{x(tick):.1f}" y="{bottom + 18}" text-anchor="middle" font-size="12" fill="#52514e">{tick}%</text>')
    for i, (model, result) in enumerate(checked.items()):
        y = top + step * i + step / 2
        low, high = interval(result)
        pct = 100 * result["correct"] / result["attempts"]
        out.append(f'<text x="{left - 14}" y="{y + 5}" text-anchor="end" fill="#0b0b0b">{NAMES[model]}</text>')
        out.append(f'<line x1="{x(low):.1f}" x2="{x(high):.1f}" y1="{y}" y2="{y}" stroke="#2a78d6" stroke-width="2" stroke-linecap="round"/>')
        out.append(f'<circle cx="{x(pct):.1f}" cy="{y}" r="6" fill="#2a78d6" stroke="#fcfcfb" stroke-width="2"/>')
        out.append(f'<text x="{x(pct):.1f}" y="{y - 10}" text-anchor="middle" font-size="12" fill="#0b0b0b">{pct:.0f}%</text>')
    out.append(f'<text x="20" y="{height - 12}" font-size="12" fill="#52514e">'
               "Lines are 95% bootstrap intervals over paragraphs. The axis starts at 50%.</text></svg>")
    path = ROOT / "assets/unseen-results.svg"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", help="score this JSONL file instead of the published rows")
    parser.add_argument("--set", choices=("development", "unseen"), default="unseen")
    parser.add_argument("--chart", action="store_true", help="redraw the README chart")
    args = parser.parse_args()
    if not args.rows:
        checked = report()
        if args.chart:
            chart(checked)
        return
    rows, paragraphs = load_rows(args.rows), load_paragraphs(args.set)
    models = [m for m in dict.fromkeys(row["model"] for row in rows)
              if any(r["model"] == m and r["paragraph"] in paragraphs for r in rows)]
    if not models:
        raise SystemExit(f"No rows for the {args.set} paragraphs in {args.rows}")
    print(f"{args.set} paragraphs, {args.rows}")
    main_table(rows, paragraphs, models, title="Your run")
    field_table(rows, paragraphs, models)


if __name__ == "__main__":
    main()
