"""Send the paragraphs to a model and save one JSON line per call. Standard library only.

    python3 src/run.py --dry-run
    OPENROUTER_API_KEY=... python3 src/run.py --models gemma-4-31b --out results/my-run.jsonl

The key comes only from OPENROUTER_API_KEY (or GROQ_API_KEY for the Groq entry).
Before each call the runner records the most that call could cost. It stops when that
amount would take the total past --limit-usd. Running the same command again resumes.
"""
import argparse
import json
import math
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

from bench import ROOT, is_valid_answer, load_paragraphs, load_rows

OPENROUTER = "https://openrouter.ai/api/v1"
GROQ = "https://api.groq.com/openai/v1"
MAX_INPUT_BYTES = 3500  # a token is at least one byte, so this stays under MAX_INPUT_TOKENS
MAX_INPUT_TOKENS = 4096
GROQ_GAP = 6.4  # seconds between calls on the free tier

# id, endpoint, reasoning setting, output cap, highest accepted USD per million input and output tokens
# (prices seen on 23 December 2026)
OFF, LOW, MEDIUM = {"enabled": False}, {"effort": "low"}, {"effort": "medium"}
MODELS = {
    "qwen-3.8-27b": ("qwen/qwen3.8-27b", "coreweave/fp8", OFF, 2048, .20, 1.25),
    "gemma-4-31b": ("google/gemma-4-31b-it", "coreweave/fp4", OFF, 2048, .10, .34),
    "qwen-4-35b": ("qwen/qwen4-35b-a3b", "coreweave/bf16", OFF, 2048, .06, .36),
    "gpt-oss-120b-medium": ("openai/gpt-oss-120b", "coreweave/fp4", MEDIUM, 2048, .03, .17),
    "gpt-oss-120b-low": ("openai/gpt-oss-120b", "coreweave/fp4", LOW, 2048, .03, .17),
    "gpt-oss-20b-low": ("openai/gpt-oss-20b", "coreweave/fp4", LOW, 2048, .03, .13),
    "gemma-4-26b": ("google/gemma-4-26b-a4b-it", "coreweave/bf16", OFF, 2048, .10, .30),
    "qwen-3.8-27b-groq": ("qwen/qwen3.8-27b", None, "none", 300, .80, 4.00),
}
FINALISTS = ["qwen-3.8-27b", "gemma-4-31b", "qwen-4-35b", "gpt-oss-120b-medium"]
FATAL = {"http_401", "http_402", "http_403", "http_404", "wrong_host", "over_reserved_cost"}
RETRY_LATER = ("http_", "network", "wrong_host")


def is_groq(name):
    return MODELS[name][1] is None


def read_prompt(name):
    return (ROOT / "prompts" / f"{name}.txt").read_text(encoding="utf-8").rstrip("\n")


def build_request(name, prompt, text):
    model_id, endpoint, reasoning, cap, price_in, price_out = MODELS[name]
    body = {
        "model": model_id,
        "temperature": 0,
        "response_format": json.loads((ROOT / "prompts/response_format.json").read_text(encoding="utf-8")),
        "messages": [{"role": "system", "content": prompt},
                     {"role": "user", "content": json.dumps({"answer": text}, ensure_ascii=False)}],
    }
    if is_groq(name):
        body.update(max_completion_tokens=cap, reasoning_effort=reasoning)
    else:
        body.update(max_tokens=cap, reasoning=reasoning, provider={
            "only": [endpoint], "allow_fallbacks": False, "require_parameters": True,
            "max_price": {"prompt": price_in, "completion": price_out, "request": 0}})
    if len(json.dumps(body, ensure_ascii=False).encode()) > MAX_INPUT_BYTES:
        raise SystemExit("Request is too large for the cost limit to be reliable")
    return body


def worst_case(name):
    """The most one call can cost at the price ceiling."""
    _, _, _, cap, price_in, price_out = MODELS[name]
    return (MAX_INPUT_TOKENS * price_in + cap * price_out) / 1e6


def post(url, key, body):
    """The only function that uses the network."""
    request = urllib.request.Request(url, json.dumps(body).encode(), {
        "Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "curl/8"})
    with urllib.request.urlopen(request, timeout=48) as response:
        return json.load(response)


def call(name, paragraph, run, prompt, prompt_name, key, send=post):
    model_id, endpoint, _, _, price_in, price_out = MODELS[name]
    groq = is_groq(name)
    row = {
        "model": name, "paragraph": paragraph["id"], "run": run, "prompt": prompt_name, "model_id": model_id,
        "host": "Groq" if groq else None, "precision": None if groq else endpoint.split("/")[1],
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "seconds": None, "input_tokens": None, "output_tokens": None, "reasoning_tokens": None,
        "cached_input_tokens": None, "cost_usd": None, "error": None, "answer": None,
    }
    body = build_request(name, prompt, paragraph["text"])
    start = time.monotonic()
    try:
        reply = send((GROQ if groq else OPENROUTER) + "/chat/completions", key, body)
        usage = reply.get("usage") or {}
        row.update(
            input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
            reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            cached_input_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
        cost = usage.get("cost")
        if cost is None and groq and row["input_tokens"] is not None and row["output_tokens"] is not None:
            cost = (row["input_tokens"] * price_in + row["output_tokens"] * price_out) / 1e6
        if cost is not None and math.isfinite(float(cost)) and float(cost) >= 0:
            row["cost_usd"] = float(cost)
        if not groq:
            row["host"] = reply.get("provider")
        if "error" in reply:
            row["error"] = f"http_{reply['error'].get('code') or 'provider'}"
        elif not groq and str(row["host"]).lower() != endpoint.split("/")[0]:
            row["error"] = "wrong_host"
        else:
            content = reply["choices"][0]["message"].get("content")
            if not content:
                row["error"] = "empty_output"
            else:
                answer = json.loads(content)
                if is_valid_answer(answer):
                    row["answer"] = answer
                else:
                    row["error"] = "invalid_schema"
    except urllib.error.HTTPError as error:
        row["error"] = f"http_{error.code}"  # the body is not saved, it can hold account details
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        row["error"] = "network"
    except json.JSONDecodeError:
        row["error"] = "invalid_json"
    except (KeyError, IndexError, TypeError, AttributeError):
        row["error"] = "unexpected_reply"
    row["seconds"] = round(time.monotonic() - start, 4)
    if (row["cost_usd"] or 0) > worst_case(name):
        row["error"] = "over_reserved_cost"
    return row


def append(path, item):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(item, ensure_ascii=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def spent(ledger):
    """Worst case for each call, replaced by the real cost once it is known."""
    amounts = {}
    for item in load_rows(ledger):
        amounts[item["call"]] = item["usd"]
    return sum(amounts.values())


def plan(models, paragraphs, runs, rows):
    """Calls still to make. A bad answer from a model counts. A failed connection is tried again."""
    done = {(r["model"], r["paragraph"], r["run"]) for r in rows if not str(r["error"]).startswith(RETRY_LATER)}
    return [(m, k, r) for r in range(1, runs + 1) for k in paragraphs for m in models if (m, k, r) not in done]


def execute(jobs, paragraphs, prompt, prompt_name, keys, out, limit, workers=1, send=post, sleep=time.sleep):
    """Run the jobs and return the reason for stopping early, or None."""
    ledger = out.with_suffix(".ledger.jsonl")
    if any(is_groq(job[0]) for job in jobs):
        workers = 1
    stop, errors, running, jobs = None, 0, {}, list(jobs)
    with ThreadPoolExecutor(workers) as pool:
        while (jobs and not stop) or running:
            while jobs and len(running) < workers and not stop:
                name, key, run = jobs[0]
                amount = worst_case(name)
                if spent(ledger) + amount > limit:
                    stop = "spending limit"
                    break
                jobs.pop(0)
                call_id = time.time_ns()
                append(ledger, {"call": call_id, "usd": amount})
                future = pool.submit(call, name, paragraphs[key], run, prompt, prompt_name, keys[is_groq(name)], send)
                running[future] = call_id
            if not running:
                break
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                row, call_id = future.result(), running.pop(future)
                append(out, row)
                if row["cost_usd"] is not None:
                    append(ledger, {"call": call_id, "usd": row["cost_usd"]})
                print(row["model"], row["paragraph"], row["run"], row["error"] or "ok", flush=True)
                errors = errors + 1 if row["error"] else 0
                if row["error"] in FATAL or errors >= 3:
                    stop = stop or f"error: {row['error']}"
                if row["host"] == "Groq" and jobs and not stop:
                    sleep(max(0, GROQ_GAP - row["seconds"]))
    return stop


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=FINALISTS)
    parser.add_argument("--prompt", choices=("first", "revised"), default="revised")
    parser.add_argument("--set", choices=("development", "unseen"), default="unseen")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=1, metavar="1-16")
    parser.add_argument("--limit-usd", type=float, default=.25)
    parser.add_argument("--out", type=Path, default=ROOT / "results/my-run.jsonl")
    parser.add_argument("--dry-run", action="store_true", help="show the plan and the highest possible cost, call nothing")
    args = parser.parse_args(argv)
    if not (math.isfinite(args.limit_usd) and args.limit_usd > 0) or args.runs < 1:
        parser.error("--limit-usd and --runs must be positive")

    paragraphs = {k: p for k, p in load_paragraphs(args.set).items() if p["text"]}
    rows = load_rows(args.out)
    if any("prompt" not in row for row in rows):
        raise SystemExit("That file holds the published rows. Choose another --out file.")
    if any(row["prompt"] != args.prompt for row in rows):
        raise SystemExit("That file was made with the other prompt. Choose another --out file.")
    jobs = plan(args.models, paragraphs, args.runs, rows)
    prompt = read_prompt(args.prompt)
    for name, key, _ in jobs:
        build_request(name, prompt, paragraphs[key]["text"])
    print(f"{len(jobs)} calls to make, at most ${sum(worst_case(job[0]) for job in jobs):.4f}, limit ${args.limit_usd:.2f}")
    if args.dry_run or not jobs:
        return
    keys = {}
    for groq in {is_groq(job[0]) for job in jobs}:
        variable = "GROQ_API_KEY" if groq else "OPENROUTER_API_KEY"
        keys[groq] = os.environ.get(variable, "").strip()
        if not keys[groq]:
            raise SystemExit(f"Set {variable} first")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stop = execute(jobs, paragraphs, prompt, args.prompt, keys, args.out, args.limit_usd, args.workers)
    print(f"Spent or reserved ${spent(args.out.with_suffix('.ledger.jsonl')):.4f}")
    if stop:
        raise SystemExit(f"Stopped early: {stop}")


if __name__ == "__main__":
    main()
