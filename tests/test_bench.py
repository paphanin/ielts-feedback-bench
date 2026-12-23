"""Offline tests. Any attempt to open a network connection fails the test."""
import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import run
import score
from bench import FIELDS, ROOT, load_paragraphs, load_rows, quote_status

ANSWER = {"on": True, "who": "My uncle girl", "activity": "learn Thai sign language", "time": "The lesson take one hour forty minute"}
FILES = ("first-prompt", "revised-prompt", "revised-prompt-groq")


def reply(answer=ANSWER, **extra):
    content = answer if isinstance(answer, str) or answer is None else json.dumps(answer)
    return {"provider": "CoreWeave", "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 260, "completion_tokens": 40, "cost": .00004}, **extra}


class Offline(unittest.TestCase):
    def setUp(self):
        blocked = patch("urllib.request.urlopen", side_effect=AssertionError("network used"))
        blocked.start()
        self.addCleanup(blocked.stop)


class RunnerTests(Offline):
    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "rows.jsonl"
        self.unseen = load_paragraphs("unseen")

    def run_jobs(self, send, jobs=None, limit=.25, workers=1, model="gemma-4-31b"):
        jobs = jobs or [(model, "h05", 1)]
        keys = {True: "dummy-key", False: "dummy-key"}
        with contextlib.redirect_stdout(io.StringIO()):
            return run.execute(jobs, self.unseen, "prompt", "revised", keys, self.out, limit, workers, send, lambda s: None)

    def one_row(self, result, model="gemma-4-31b"):
        def send(*args):
            if isinstance(result, Exception):
                raise result
            return result
        self.run_jobs(send, model=model)
        return load_rows(self.out)[-1]

    def test_good_answer_is_saved(self):
        row = self.one_row(reply())
        self.assertEqual((row["answer"], row["error"], row["cost_usd"]), (ANSWER, None, .00004))
        self.assertAlmostEqual(run.spent(self.out.with_suffix(".ledger.jsonl")), .00004)

    def test_bad_replies_become_errors(self):
        for result, error in ((reply("{"), "invalid_json"), (reply({}), "invalid_schema"), (reply(None), "empty_output"),
                              (reply({**ANSWER, "on": "yes"}), "invalid_schema"), (reply(provider="Other"), "wrong_host"),
                              ({}, "wrong_host"), (urllib.error.URLError("down"), "network")):
            with self.subTest(error=error):
                row = self.one_row(result)
                self.assertEqual((row["error"], row["answer"]), (error, None))

    def test_http_error_saves_no_body_and_keeps_the_reservation(self):
        body = io.BytesIO(b"account secret-account")
        row = self.one_row(urllib.error.HTTPError("url", 429, "slow down", {}, body))
        self.assertEqual(row["error"], "http_429")
        self.assertNotIn("secret-account", self.out.read_text())
        self.assertAlmostEqual(run.spent(self.out.with_suffix(".ledger.jsonl")), run.worst_case("gemma-4-31b"))

    def test_key_is_never_written(self):
        self.one_row(reply())
        for path in self.out.parent.iterdir():
            self.assertNotIn("dummy-key", path.read_text())

    def test_limit_stops_before_the_request(self):
        calls = []
        stop = self.run_jobs(lambda *a: calls.append(a), limit=run.worst_case("gemma-4-31b") / 2)
        self.assertEqual((stop, calls, self.out.exists()), ("spending limit", [], False))

    def test_limit_counts_calls_in_flight(self):
        jobs = [("gemma-4-31b", key, 1) for key in list(self.unseen)[:8]]
        calls = []

        def send(*args):
            calls.append(args)
            return reply(usage={"prompt_tokens": 260, "completion_tokens": 40})  # no cost reported
        stop = self.run_jobs(send, jobs, limit=run.worst_case("gemma-4-31b") * 3.5, workers=8)
        self.assertEqual((stop, len(calls)), ("spending limit", 3))

    def test_resume_skips_bad_answers_but_retries_connections(self):
        rows = [{"model": "gemma-4-31b", "paragraph": key, "run": 1, "error": error}
                for key, error in (("h01", None), ("h02", "invalid_json"), ("h03", "http_429"), ("h04", "network"))]
        self.assertEqual([job[1] for job in run.plan(["gemma-4-31b"], ["h01", "h02", "h03", "h04", "h05"], 1, rows)],
                         ["h03", "h04", "h05"])

    def test_request_settings(self):
        for name, (model_id, endpoint, reasoning, cap, *_) in run.MODELS.items():
            body = run.build_request(name, "prompt", "text")
            self.assertEqual((body["model"], body["temperature"]), (model_id, 0))
            self.assertEqual(json.loads(body["messages"][1]["content"]), {"answer": "text"})
            if endpoint is None:
                self.assertEqual((body["max_completion_tokens"], body["reasoning_effort"]), (300, "none"))
            else:
                self.assertEqual((body["max_tokens"], body["reasoning"]), (2048, reasoning))
                self.assertEqual(body["provider"]["only"], [endpoint])
                self.assertFalse(body["provider"]["allow_fallbacks"])

    def test_dry_run_needs_no_key(self):
        text = io.StringIO()
        with patch.dict("os.environ", {}, clear=True), contextlib.redirect_stdout(text):
            run.main(["--dry-run", "--set", "development", "--prompt", "first", "--out", str(self.out)])
        self.assertIn("184 calls", text.getvalue())  # 23 published paragraphs x 4 models x 2 runs

    def test_missing_key_stops(self):
        with patch.dict("os.environ", {}, clear=True), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                run.main(["--out", str(self.out)])
        self.assertIn("OPENROUTER_API_KEY", str(caught.exception))

    def test_published_rows_cannot_be_appended_to(self):
        with self.assertRaises(SystemExit):
            run.main(["--dry-run", "--out", str(ROOT / "results/revised-prompt.jsonl")])


class ScorerTests(Offline):
    def test_quote_check(self):
        text = "Open the RED\ndoor."
        self.assertEqual(quote_status("“THE red   door”", text), "found")
        for quote in ("red doors", "red-door", "red, door", "red ... door"):
            self.assertEqual(quote_status(quote, text), "not_found")
        for quote in ("", "  ", '""'):
            self.assertEqual(quote_status(quote, text), "missing")

    def test_false_missed_and_failed_are_counted(self):
        base = {"model": "m", "run": 1, "error": None}
        rows = [{**base, "paragraph": "h05", "answer": {**ANSWER, "time": ""}},
                {**base, "paragraph": "h01", "answer": {"on": True, "who": "A girl", "activity": "", "time": "invented"}},
                {**base, "paragraph": "h19", "answer": None, "error": "invalid_json"}]
        unseen = load_paragraphs("unseen")
        raw, checked = score.evaluate(rows, unseen, "m"), score.evaluate(rows, unseen, "m", checked=True)
        self.assertEqual((raw["attempts"], raw["correct"], raw["failed"]), (3, 0, 1))
        self.assertEqual((raw["missed"]["time"], raw["false"]["time"], raw["missed"]["activity"]), (1, 1, 1))
        self.assertEqual((checked["false"]["time"], checked["bad_quotes"]), (0, 1))

    def test_later_retry_replaces_failure(self):
        row = {"model": "m", "paragraph": "h05", "run": 1, "answer": None}
        result = score.evaluate([row, {**row, "answer": ANSWER}], load_paragraphs("unseen"), "m")
        self.assertEqual((result["attempts"], result["correct"], result["failed"]), (1, 1, 0))

    def test_interval_does_not_shrink_when_runs_are_repeated(self):
        once = {"by_paragraph": {i: [i % 2] for i in range(30)}}
        twice = {"by_paragraph": {i: [i % 2] * 2 for i in range(30)}}
        self.assertEqual(score.interval(once), score.interval(twice))


class PublishedFilesTests(Offline):
    def test_paragraphs(self):
        dev, unseen = load_paragraphs("development"), load_paragraphs("unseen")
        self.assertEqual((len(dev), len(unseen)), (24, 30))
        self.assertEqual([k for k, p in dev.items() if p["text"] is None], ["copy"])
        self.assertTrue(all(p["label_reason"] for p in unseen.values()))
        self.assertTrue(all(set(p["labels"]) == set(FIELDS) for p in (dev | unseen).values()))

    def test_withheld_quotes_are_blank(self):
        rows = [r for name in FILES for r in load_rows(ROOT / f"results/{name}.jsonl") if r["paragraph"] == "copy"]
        self.assertEqual(len(rows), 18)
        for row in rows:
            self.assertEqual([row["answer"][f] for f in ("who", "activity", "time")], [None] * 3)

    def test_every_planned_call_is_present_once(self):
        first, revised, groq = ({(r["model"], r["paragraph"], r["run"]) for r in load_rows(ROOT / f"results/{n}.jsonl")} for n in FILES)
        dev, unseen = load_paragraphs("development"), load_paragraphs("unseen")
        self.assertEqual({j for j in first if "thinking" not in j[0]}, {(m, k, r) for m in score.FIRST_ROUND for k in dev for r in (1, 2)})
        self.assertEqual(revised, {(m, k, r) for m in score.FINALISTS for k, runs in
                                   [(k, (1,)) for k in dev] + [(k, (1, 2)) for k in unseen] for r in runs})
        self.assertEqual({k for _, k, _ in groq}, set(unseen) | {"neighbour"})

    def test_readme_tables_match_the_scorer(self):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            score.report()
        printed = [line for line in text.getvalue().splitlines() if line.startswith("|")]
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        in_readme = [line for line in readme.splitlines() if re.match(r"\|.*\|$", line)]
        self.assertGreater(len(printed), 40)
        for line in printed:
            self.assertIn(line, in_readme)


class SuiteTests(unittest.TestCase):
    def test_no_test_helper_hides_a_unittest_method(self):
        """An early version had a helper called `fail`, which switched off self.fail()."""
        for case in (Offline, RunnerTests, ScorerTests, PublishedFilesTests):
            hidden = {n for n in vars(case) if not n.startswith("_") and hasattr(unittest.TestCase, n)}
            self.assertLessEqual(hidden, {"setUp"})


if __name__ == "__main__":
    unittest.main()
