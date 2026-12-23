# Asking two models

This follow-up tested whether Qwen 3.8 27B and GPT-6 Luna do better together than Qwen alone. On 40 new paragraphs, the combined rule got 71 of 80 checks fully right, against 52 for Qwen. **It passed the mark set before the test. But Luna alone got 74, at about half the cost of asking both.**

[Back to the main report](../README.md)

## Why I ran it

The main study used short paragraphs. I then tested both models on 30 longer ones, twice each. Each model missed 4 of the 28 chances to find a real reason, but not always in the same paragraphs. Combining their saved answers looked better.

I only noticed that after seeing the answers, so it could have been luck. To test it fairly, I fixed the rule, the labels and the pass mark, then ran both models on 40 new paragraphs.

## How it worked

### Paragraphs and labels

The 40 paragraphs are invented and 63–70 words long. All are on topic. There are five for each of the eight combinations of child or family, activity and reason.

1. One AI model wrote the paragraphs and the labels.
2. The same model labelled a shuffled copy without seeing its first labels.
3. A different AI model labelled the shuffled copy without seeing either set.

All three sets agreed on all 40 paragraphs. No teacher checked them.

One paragraph, `new01`, was rewritten before any model was called. It did not say whether a delay would still apply if the library closed later. Its label did not change. This paragraph matters below.

### The combining rule

- Send the paragraph to both models at the same time, and check each model's quotes separately.
- **Child or family, reason, and on topic** count if either model finds them.
- **Activity** counts only if both models find it.
- If both models find a point, show Qwen's quote. Otherwise show the quote from the model that found it.
- If one model fails, use the other. If both fail, the check fails.

### The quote check

Trim the quote and remove one pair of surrounding quotation marks. It must then have 1 to 18 words and appear in the paragraph. Only case and spacing may differ. A model that says the paragraph is off topic gets no credit for the other points. The 18-word limit was not part of the scoring in the main report.

### Settings

| Setting | Qwen | Luna |
| --- | --- | --- |
| Model | `qwen/qwen3.8-27b` | `openai/gpt-6-luna` |
| Host, through OpenRouter | CoreWeave, FP8 | OpenAI |
| Thinking | Off | Low effort |
| Output limit | 192 tokens | 2,048 tokens |
| Temperature | 0 | Not set |
| Prompt | [`revised.txt`](../prompts/revised.txt) | [`revised-luna.txt`](../prompts/revised-luna.txt) |

Luna's prompt is the same as Qwen's, with two extra sentences asking for the strongest direct evidence of time. Both used the same [response format](../prompts/response_format.json), with no fallback host, data collection denied and zero data retention required. Extra spaces were removed before sending. Each call could take up to 25 seconds. No call failed. The calls were made on 23 December 2026.

## Results

| 80 checks | Qwen | Luna | Combined |
| --- | ---: | ---: | ---: |
| All four judgements right | **52** | **74** | **71** |
| Wrongly credited: child or family / activity / reason | 0 / 20 / 2 | 3 / 2 / 0 | 3 / 2 / 2 |
| Missed: on topic / child or family / activity / reason | 2 / 0 / 2 / 2 | 0 / 0 / 0 / 1 | 0 / 0 / 2 / 1 |
| Paragraphs with a different decision in the second run, of 40 | 0 | 4 | 4 |
| Median wait | 0.94 s | 2.27 s | 2.40 s |
| 95th percentile wait | 4.26 s | 3.68 s | 5.00 s |
| Slowest wait | 11.73 s | 5.93 s | 11.73 s |
| Cost per 1,000 checks | $0.115 | $0.130 | $0.245 |

Where a cell has several numbers, they follow the order in the first column. The combined wait is the slower of the two calls.

| Condition | Qwen | Combined | Met? |
| --- | ---: | ---: | ---: |
| (a) More checks fully right than Qwen | 52 | 71 | Yes |
| (b) Fewer real reasons missed than Qwen | 2 | 1 | Yes |
| (c) At most 2 more false reasons than Qwen | 2 | 2 | Yes |

| Comparison | All four right | 95% interval |
| --- | ---: | ---: |
| Combined minus Qwen | +23.8 points | +10 to +39 |
| Combined minus Luna | -3.8 points | -10 to +0 |

The intervals resample paragraphs, as in the main report. The gain over Qwen is clear on this set. The difference between combined and Luna is not.

## Why the pass is weaker than it looks

**Condition (b) rests on one paragraph.** Both of Qwen's missed reasons came from `new01`, the one rewritten before the test. Qwen found the reason both times, but quoted 19 words, and the limit is 18. Without that paragraph, neither model misses a reason and condition (b) fails.

| Counting | Checks | Qwen right | Luna right | Combined right | Reasons missed: Qwen / Luna / Combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| All answers, as planned | 80 | 52 | 74 | 71 | 2 / 1 / 1 |
| Without the rewritten paragraph | 78 | 52 | 73 | 70 | 0 / 0 / 0 |
| Answers after 8 seconds count as failures | 80 | 50 | 74 | 71 | 3 / 1 / 1 |

I chose to count the results without `new01` after seeing them, so that row is not part of the pass mark. The last row shows what happens if a slow answer is not used.

**Luna alone did as well or better.** It got more checks fully right, credited no false reasons, and missed the same number of real ones. It cost $0.130 per 1,000 checks, against $0.245 for both. Comparing the rule with Luna was not one of the conditions.

**Most of the gain is about activity, not reasons.** Qwen credited an activity that was not there 20 times, mostly for general reading or visiting. Requiring both models to agree cut that to 2. Adding only that part of the rule to Qwen gives 70 of 80, almost the full 71. The problem the rule was meant to solve, missed reasons, hardly appeared in this set.

## What the combined rule still got wrong

Nine checks were wrong, from six paragraphs.

- **Quote check, 3 checks.** In `new01`, both quotes were too long in one run. In `new07`, Qwen left out the word "there" in both runs, so its quote was not exact and the activity lost its second vote.
- **Something credited that was not there, 6 checks.** In `new11`, both models took a staff member who "signs children in" as the child's activity. In `new24` and `new10`, Luna counted the writer and "a pretend family" as the child or family. In `new25`, Qwen took "the children have to do it carefully" as a reason in both runs. In one of them, Luna also counted the writer.

This shows the cost of accepting a point from either model: one model's mistake is enough.

## All three sets

Only the last set was a planned test of the rule. **The combined scores on the two earlier sets were worked out afterwards, from saved answers.** The rule was chosen on the longer set, so its score there is likely to look too good.

| Set | Qwen right | Luna right | Combined right | Real reasons missed: Qwen / Luna / Combined | False reasons: Qwen / Luna / Combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| First unseen set, worked out afterwards | 52/60 | 56/60 | 57/60 | 2 / 0 / 0 of 24 | 2 / 2 / 2 |
| Longer set, worked out afterwards | 50/60 | 53/60 | 55/60 | 4 / 4 / 2 of 28 | 2 / 3 / 3 |
| **New set, planned test** | 52/80 | 74/80 | 71/80 | 2 / 1 / 1 of 40 | 2 / 0 / 2 |
| All three | 154/200 | 183/200 | 183/200 | 8 / 5 / 3 of 92 | 6 / 5 / 7 |

"Of 24", "of 28" and "of 40" are the chances to find a real reason, counting both runs. All three sets use the 18-word quote check here.

The sets are not identical tests. The first has 28–45 words per paragraph and includes two off-topic ones. The longer set has 59–66 words. On the first set, Luna used the revised prompt without the two extra sentences, an output limit of 4,000 tokens and no pinned host, though OpenAI answered every call. Qwen's limit there was 2,048 tokens.

## What I decided

The course's live check uses both models, for two reasons:

- Over all three sets, the combined rule missed the fewest real reasons: 3 of 92, against 5 for Luna and 8 for Qwen.
- It can still give an answer if one provider fails. No call failed in this test, so that benefit was not measured.

The first reason is modest. The two-check lead over Luna comes entirely from the longer set, where I first noticed the rule. On the planned test they tied. Across all three sets, combined and Luna each got 183 of 200 checks fully right, and combined credited more false reasons, 7 against 5.

**Luna alone is a reasonable, cheaper choice.** It is simpler, costs about half as much and did at least as well on the planned test.

## Limits

- **Small and invented.** An AI wrote the 40 paragraphs, evenly spread over the combinations. Real learners' writing will differ.
- **No teacher.** Agreement between AI models does not prove that a label is right.
- **Shorter than the task allows.** The course asks for 60–90 words. No paragraph here has more than 70.
- **Nothing off topic.** The new set does not test unrelated or hostile text.
- **Quotes were not graded.** A quote can be exact without being the best evidence.
- **Two runs are not two samples.** One paragraph can change a count by 2.
- **One session.** Waits, prices and hosts can change. Two Qwen calls took more than 8 seconds, and I do not know why.

## Data and scoring

- Paragraphs and labels: [`data/two-model-test.json`](../data/two-model-test.json), [`data/longer.json`](../data/longer.json) and [`data/unseen.json`](../data/unseen.json)
- Saved answers: [`results/two-model-test.jsonl`](../results/two-model-test.jsonl), [`results/longer.jsonl`](../results/longer.jsonl) and [`results/unseen-luna.jsonl`](../results/unseen-luna.jsonl). Qwen's answers for the first set are in [`results/revised-prompt.jsonl`](../results/revised-prompt.jsonl).

`python3 src/score.py` rebuilds every results table on this page. Request ids were removed. Start times and token counts were not saved for Luna on the first set, and no written reasons were recorded for the labels in the new set. Trial calls made while preparing the longer set are not included, nor are requests refused by a rate limit before they reached a model.
