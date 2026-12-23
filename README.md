# IELTS Feedback Bench

Can a small, cheap language model tell whether a learner has developed an idea, and point to the words that show it? On 30 unseen paragraphs, **the best three models got every judgement right about 85% of the time**, for $0.03 to $0.11 per 1,000 checks. The test is too small to pick a winner among them. The hardest part was telling a real reason from a claim that only sounds like one.

[Results](#results) · [Where the models went wrong](#where-the-models-went-wrong) · [Follow-up: two models](#follow-up-asking-two-models) · [Limits](#limits) · [Reproduce the tables](#reproduce-the-tables)

## The task

The setting is a bilingual IELTS writing course. Learners take the sentence "Sunday opening is good for children", about a library, and develop it into a paragraph. The model makes four judgements:

| Judgement | Yes | No |
| --- | --- | --- |
| On topic | Any real attempt in English, even a weak one | Another subject, an attack on the prompt, or only an argument for evenings |
| Child or family | "my niece is eight" | "children", "many families" |
| Activity | "print their own badges" | "read books", "visit the library" |
| Reason one extra evening hour is too short | "The lesson take one hour forty minute" | "one hour is not enough" |

For the last three, the model must copy the learner's exact words. An empty string means the point is missing. A paragraph counts as right only if all four judgements match the label.

## Results

![Share of unseen checks with all four judgements right, with 95% intervals. Qwen 3.8 87%, Gemma 85%, Qwen 4 85%, gpt-oss-120b 80%.](assets/unseen-results.svg)

| Model | All four right | After quote check | 95% interval | Decision changed between runs | Failed calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen 3.8 27B | 52/60 | **52/60** | 73–97% | 0/30 | 0 |
| Gemma 4 31B | 51/60 | **51/60** | 72–97% | 1/30 | 0 |
| Qwen 4 35B A3B | 51/60 | **51/60** | 73–95% | 5/30 | 0 |
| gpt-oss-120b, medium | 49/60 | **48/60** | 67–92% | 4/29 | 1 |

Each model saw 30 paragraphs twice. "After quote check" removes credit when the quoted words are not in the paragraph. That changed one answer: gpt-oss-120b wrote "my friend's little sister" where the learner wrote "My friend has a little sister". Its one failed call used all 2,048 output tokens and returned broken JSON. It counts as wrong.

The labels are uneven, but not enough to explain these scores. Giving every paragraph the most common set of labels would score 8/30.

### Is one model better?

| Comparison | Difference | 95% interval |
| --- | ---: | ---: |
| Qwen 3.8 27B minus Gemma 4 31B | +1.7 points | -12 to +15 |
| Qwen 3.8 27B minus Qwen 4 35B A3B | +1.7 points | -10 to +13 |
| Qwen 3.8 27B minus gpt-oss-120b, medium | +6.7 points | -3 to +18 |

Every interval includes zero, so this test does not separate the four models. They do differ in the kind of mistake they make:

| Model | On topic | Child or family | Activity | Reason |
| --- | ---: | ---: | ---: | ---: |
| Qwen 3.8 27B | 0 / 0 | 0 / 0 | 6 / 0 | 2 / 2 |
| Gemma 4 31B | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 7 |
| Qwen 4 35B A3B | 0 / 1 | 0 / 1 | 1 / 1 | 6 / 1 |
| gpt-oss-120b, medium | 0 / 0 | 0 / 1 | 3 / 0 | 4 / 6 |

Qwen 3.8 was the most consistent, with the same decisions in both runs. It was too generous about activities. Gemma never credited a vague activity, but it missed the most real reasons. Which mistake matters more depends on the use: one praises work that is not there, the other overlooks work that is.

### Cost and time

| Model | Input tokens | Output tokens | Cost per 1,000 checks | Median time | Slowest |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen 3.8 27B | 258 | 43 | $0.105 | 0.83 s | 4.32 s |
| Gemma 4 31B | 262 | 36 | $0.038 | 0.75 s | 5.27 s |
| Qwen 4 35B A3B | 269 | 38 | $0.030 | 0.75 s | 1.39 s |
| gpt-oss-120b, medium | 311 | 814 | $0.148 | 12.92 s | 24.17 s |

Costs are what OpenRouter reported on 23 December 2026. Prices change. The times include the network and up to 16 calls running at once, so they do not show a model's general speed. For example, gpt-oss-120b had a median of 4.52 seconds in the first round, with one call at a time and a different prompt. It also used reasoning, while the other three had thinking turned off.

## Where the models went wrong

**1. Treating a claim as a reason.** One development paragraph ends:

> In the evening the library open only one more hour, so it is not enough time for choose books and listen to the story.

It says the hour is too short, but not why. With the first prompt, all seven model settings credited it as a reason in both runs, 14 times out of 14.

**2. Using a true detail in the wrong place.** Unseen paragraph `h29` fooled all four models in both runs:

> My little neighbour lives far from town on weekends and spends two hours travelling back on Sunday. […] On weekdays the library is next to his school. He says one hour is too short.

They quoted the two-hour journey as the reason. But that journey is on Sunday. It says nothing about a weekday evening. The quote is exact, so a quote check cannot catch this.

**3. Missing a reason in imperfect English.** Unseen paragraph `h05`:

> My uncle girl want learn Thai sign language at library Sunday. The lesson take one hour forty minute so evening extra hour she cannot learn to the end.

The reason is clear: the lesson lasts longer than the hour. Both Qwen models found it in both runs. Gemma and gpt-oss-120b missed it in both runs. This matters for a tool meant for language learners, whose English will often look like this.

## What the revised prompt changed

I tested seven model settings with a first prompt, then rewrote it, mainly the part about reasons, and kept four models.

| Model | All four right | After quote check | Reason: wrongly credited / missed | Quotes not in the text |
| --- | ---: | ---: | ---: | ---: |
| Gemma 4 31B | **43/48** | 43/48 | 2 / 0 | 0/79 |
| gpt-oss-120b, medium | **38/48** | 38/48 | 7 / 0 | 0/81 |
| Qwen 3.8 27B | **38/48** | 38/48 | 10 / 0 | 0/86 |
| Qwen 4 35B A3B | **38/48** | 38/48 | 8 / 0 | 0/82 |
| gpt-oss-20b, low | **31/48** | 30/48 | 10 / 0 | 3/85 |
| gpt-oss-120b, low | **29/48** | 29/48 | 7 / 3 | 2/76 |
| Gemma 4 26B A4B | **28/48** | 28/48 | 8 / 0 | 2/96 |

| Model | First: all four right | Revised: all four right | First: reason errors | Revised: reason errors |
| --- | ---: | ---: | ---: | ---: |
| Qwen 3.8 27B | 19/24 | 21/24 | 5 / 0 | 1 / 1 |
| Gemma 4 31B | 22/24 | 16/24 | 1 / 0 | 2 / 5 |
| Qwen 4 35B A3B | 19/24 | 19/24 | 4 / 0 | 2 / 2 |
| gpt-oss-120b, medium | 19/24 | 19/24 | 4 / 0 | 0 / 3 |

Reason errors are shown as wrongly credited / missed.

The new prompt was stricter, and all four models started to miss some real reasons. Qwen 3.8 gained overall. **Gemma got worse, from 22 to 16 out of 24**, mostly because it missed five real reasons that it had found before. A prompt written to fix one model's mistakes can cause new ones in another. I did not run the first prompt on the unseen paragraphs, so I cannot say which prompt is better there.

## The same model on another host

I also ran Qwen 3.8 27B once through Groq with the same prompt.

| Host | All four right | Reason: wrongly credited / missed | Wrong paragraphs |
| --- | ---: | ---: | ---: |
| OpenRouter / CoreWeave, run 1 | 26/30 | 1 / 1 | h11, h13, h26, h29 |
| OpenRouter / CoreWeave, run 2 | 26/30 | 1 / 1 | h11, h13, h26, h29 |
| Groq, single run | 22/30 | 2 / 3 | h11, h13, h15, h16, h20, h21, h26, h29 |

Groq scored lower. It also credited the claim in example 1 above, which the OpenRouter host got right with this prompt. This is an observation, not proof about either host. The Groq run had an output cap of 300 tokens instead of 2,048, though no answer used more than 47. I do not know what numerical precision Groq used, and there was only one run. The practical lesson is to test the exact host you plan to use, not only the model name.

## Follow-up: asking two models

I later tested whether Qwen 3.8 and GPT-6 Luna do better together. A point counts if either model finds it, except the activity, which needs both. The rule, labels and pass mark were fixed before running it on 40 new paragraphs.

| Set | Qwen right | Luna right | Combined right | Real reasons missed: Qwen / Luna / Combined | False reasons: Qwen / Luna / Combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| First unseen set, worked out afterwards | 52/60 | 56/60 | 57/60 | 2 / 0 / 0 of 24 | 2 / 2 / 2 |
| Longer set, worked out afterwards | 50/60 | 53/60 | 55/60 | 4 / 4 / 2 of 28 | 2 / 3 / 3 |
| **New set, planned test** | 52/80 | 74/80 | 71/80 | 2 / 1 / 1 of 40 | 2 / 0 / 2 |
| All three | 154/200 | 183/200 | 183/200 | 8 / 5 / 3 of 92 | 6 / 5 / 7 |

Only the new set was a planned test. The combined scores on the other two were worked out afterwards. All three use a stricter quote check, with a limit of 18 words.

The rule passed its mark against Qwen, but **Luna alone did as well or better on the new set, at about half the cost of asking both**. One of the three pass conditions also depended on a single paragraph. The course now uses both models, because together they missed the fewest real reasons and one can cover if the other fails. That lead over Luna is only two checks, and both come from the longer set, where I first noticed the rule. Luna alone is a reasonable, cheaper choice.

[Read the full write-up](docs/two-model-test.md), including the settings, the mistakes and the limits.

## Method

This section covers the main study.

1. Test 7 model settings on 24 development paragraphs with the first prompt, two runs each.
2. Revise the prompt and keep 4 models.
3. Freeze the prompt, the labels and 30 unseen paragraphs.
4. Run the 4 models once on the development paragraphs.
5. Run them twice on the unseen paragraphs.

- **Freezing.** The revised prompt, the unseen paragraphs and their labels were fixed before any model saw them. The prompt was not changed afterwards. The original frozen file contains a paragraph I cannot publish, so you cannot check its hash here.
- **Settings.** Temperature 0, a strict JSON schema and up to 2,048 output tokens. Every OpenRouter call was pinned to CoreWeave with no fallback host. Precision was FP8 for Qwen 3.8, FP4 for Gemma 4 31B and gpt-oss, and BF16 for Qwen 4 and Gemma 4 26B.
- **Thinking.** Turned off for Qwen and Gemma, low or medium for gpt-oss. The first two Qwen 3.8 calls used default thinking. Both spent all 2,048 tokens on thinking and returned nothing. They are in the rows but not in the scores.
- **Intervals.** 95% bootstrap intervals with 10,000 resamples. They resample paragraphs, not runs, because two runs on the same paragraph are not independent.
- **Quote check.** Differences in case and spacing are allowed. Everything else must match.

An earlier exploratory round, which supplied 15 of the development paragraphs, is not included.

**A test that could not fail.** One of my offline test files had a helper named `fail`, which replaced `unittest`'s own `fail` method. A check that should have failed passed instead. I found and fixed it before accepting the Qwen and Gemma results. The suite now checks that no helper hides a `unittest` method.

## Limits

- **Small.** 30 unseen paragraphs cannot rank models this close together. The follow-up added 70, but tested only two models.
- **Short.** The main results use paragraphs of 28–45 words. The follow-up used 59–70. Longer writing may be harder.
- **Invented.** No paragraph was written by a real learner, including those with errors.
- **Labels not checked by a teacher.** In the main study they come from one AI-assisted pass. For the 40 new paragraphs in the follow-up, two AI models agreed on every label. Some cases are open to argument, so the reason for each label is in the data for the unseen and longer sets. No reasons were recorded for the other two.
- **One task.** The results cover one essay question and three points. They say nothing about IELTS bands or grammar feedback.
- **One day.** Hosts, prices and model versions can change.

Before using this with learners, I would test longer, real paragraphs, with consent, and have at least two teachers label them independently.

## Reproduce the tables

You need Python 3.9 or later. There is nothing to install, and scoring needs no key or network.

```bash
python3 src/score.py
python3 -m unittest discover -s tests -v
```

The first command rebuilds every results table on this page and in the follow-up from the saved rows. A test checks that they match.

### Run the models again

```bash
python3 src/run.py --dry-run
export OPENROUTER_API_KEY=...
python3 src/run.py --models gemma-4-31b --out results/my-run.jsonl
python3 src/score.py --rows results/my-run.jsonl
```

The runner reads the key only from the environment. Before each call it sets aside the most that call could cost, and it stops before the total for that output file passes `--limit-usd` ($0.25 by default). Run the same command again to resume. For Groq, set `GROQ_API_KEY` and use `--models qwen-3.8-27b-groq --runs 1`.

This runner is a cleaned-up version of the scripts used in the main study. It does not include the follow-up, whose settings are in the [write-up](docs/two-model-test.md#settings). It has been tested offline but has not made a live call. New runs may give different answers.

## What is in the repository

```text
data/       24 development, 30 unseen, 30 longer and 40 new paragraphs with labels
docs/       the follow-up write-up
prompts/    the first and revised prompts, the Luna version, and the JSON schema
results/    1,045 saved calls, one JSON object per line
src/        run.py calls the models, score.py rebuilds the tables
tests/      offline tests
```

**What was removed.** One development paragraph, `copy`, comes from unpublished course material. Its text and the models' quotes from it are left out. Its labels and the results of the quote check remain, so the scores do not change, but a new development run covers 23 paragraphs. I also removed request ids, rate-limit values, retry waits and duplicate copies of the cost and answer. Two errors were renamed from a Python exception to `empty_output`.

## Cite and reuse

Citation details are in [CITATION.cff](CITATION.cff). Code and data are released under the [MIT License](LICENSE).
