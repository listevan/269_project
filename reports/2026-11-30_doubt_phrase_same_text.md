# Study 2 follow-up: a doubt phrase at the same spot, base model against the released OPSA checkpoint (2026-11-30)

A CPU check, 48 problems. Scripts: `tools/doubt_shift_score.py`, `tools/doubt_shift_summary.py`. Tables:
`reports/2026-11-30_doubt_phrase_same_text_tables/` (`summary.txt` is the summary script's output, `doubt_phrases.csv`
has one row per doubt phrase).

## Why

The premise audit (`reports/2026-10-25_sum_premise_audit.md`) found that OPSA's rule puts 58% of doubt phrases in its
punished set, and that the released checkpoint's own doubt phrases have a median probability of 1.0 against the base
model's 0.64. The second number compares each model on its own responses. The checkpoint's responses are about nine
times longer and repeat themselves, and a repeated phrase is near certain whatever the training did. So that number
does not say what training did to a doubt phrase.

This check holds the text fixed. The base model answers the unanswerable problems, and every token of those
responses is scored twice with the same prompt: by the base model and by the checkpoint.

## Summary

**At the same spot the checkpoint gives a doubt phrase about the same probability on average, and it is far more
decided about it.**

| doubt phrases, first token (70 in 19 responses) | base model | checkpoint | change [95% interval] |
|---|---|---|---|
| mean probability | 0.587 | 0.516 | -0.071 [-0.155, +0.009] |
| median probability | 0.662 | 0.592 | |
| mean change over tokens of the same base probability | | | -0.037 [-0.126, +0.045] |
| the phrase is the model's top choice | 0.71 | 0.54 | |
| probability of the model's own top choice at that spot | 0.682 | 0.905 | +0.224 [+0.161, +0.292] |
| phrase gets a probability between 0.1 and 0.9 | 0.74 | 0.14 | -0.60 [-0.71, -0.49] |
| phrase gets a probability above 0.9 | 0.19 | 0.44 | |
| phrase gets a probability below 0.1 | 0.07 | 0.41 | |

The mean moves down by 0.07 with an interval that reaches zero, so a drop of up to about 0.16 is not excluded and a
real change is not shown. What clearly changed is the spread: the base model is unsure about three doubt phrases in
four, the checkpoint about one in seven. It gives a doubt phrase either nearly all the probability or nearly none.

The same holds at every spot where the base model was unsure (its top choice under 0.9, 9,753 tokens): the
checkpoint's top choice there has a mean probability of 0.923 against 0.629, and the share of written tokens between
0.1 and 0.9 falls from 0.89 to 0.13. Doubt phrases are not special in this. The checkpoint is a sharpened model, and
the doubt phrases went along.

Read with the rest of Study 2: OPSA's rule aims at the doubt phrases, the released checkpoint refuses about as often
as the base model, and on the same text it writes a doubt phrase with about the same average probability. The
"near certain" figure in the audit came from the checkpoint's own long, repeating responses.

## What ran

| Item | Value |
|---|---|
| Problems | 48 of SUM's 284 unanswerable test problems (`sum_data.load_sum(48, 0)`), the dataset's own instruction |
| Responses | one per problem from `Qwen/Qwen3-1.7B`, T = 1.0, no top-p or top-k, thinking off, at most 1,024 new tokens |
| Scoring | every response token, teacher-forced with the same prompt, by `Qwen/Qwen3-1.7B` and by `Tuwhy/Qwen3-1.7B-OPSA`, fp32 on CPU |
| Doubt phrases | the premise audit's pattern (`premise_audit.HEDGE`) in the reasoning before the last answer box, first token of each phrase |
| OPSA's punished set | the least likely 20% of tokens under the base model, in pools of 16 responses |
| Size | 33,307 tokens. 31 responses finished, 17 hit the 1,024-token cap. 19 responses hold a doubt phrase |
| Time | 95 minutes on 4 CPU cores |

Intervals are 95% bootstraps over responses. "Over tokens of the same base probability" subtracts, for each doubt
phrase, the mean change of all tokens in the same of ten base-probability bins. The checkpoint gives the base model's
text slightly less probability overall (mean 0.824 against 0.843), and tokens picked for being unlikely under one
model drift under any other, so the raw change alone would mislead.

## Caveats

- **Small.** 70 doubt phrases in 19 responses. After two of the three rounds (32 responses, 32 doubt phrases) the mean
  change read -0.17 [-0.27, -0.08]. The last 16 responses pulled it to -0.07 with an interval that reaches zero. The
  spread result did not move.
- **The cap.** 1,024 tokens against the audit's 4,096. The base model's mean response is 947 tokens, so 17 of 48
  responses were cut off. A cut response keeps its reasoning and its doubt phrases are counted, but it cannot be
  graded as a refusal, so this check does not split doubt phrases by how the response ended.
- **The base model's text.** The checkpoint is scored on text it did not write. That is the point of the check, and
  it also means these are not the probabilities the checkpoint shows on its own responses.
- **One checkpoint.** It was trained by OPSA's authors on their own data, not on SUM, and its exact base model is not
  confirmed (the audit's caveat). The check says what that checkpoint does, not what punishing doubt phrases does.
- **CPU, fp32.** The audit ran on a GPU in bf16. The base model's median here, 0.662, is close to the audit's 0.636.

## Files

`tools/doubt_shift_score.py <n problems> <rows.jsonl> [max new tokens]` writes one row per response (token ids, both
models' log-probabilities, each model's top choice). The run is seeded and can be stopped after any round of 16.
`tools/doubt_shift_summary.py <rows.jsonl> [doubt_phrases.csv]` prints the summary. The rows file (1.6 MB) is not in
git.

# Addendum: doubt phrases in the checkpoint's own responses

The same-text check says what the checkpoint would write on the base model's text. This addendum counts what it
does write. `tools/doubt_own_responses.py generate` samples the checkpoint's own responses to the first 16 problems
of the same 48 (one each, T = 1.0, at most 2,048 new tokens, CPU, 70 minutes), and `count` finds the doubt phrases
with the same pattern. A doubt phrase is a repeat when the 12 tokens ending at its first token already occurred
earlier in the response. The base model's responses are those of the same-text check (cap 1,024).

| own responses | responses | tokens | doubt phrases | per 1,000 tokens | with a doubt phrase | repeats |
|---|---|---|---|---|---|---|
| base model, all 48 problems | 48 | 33,307 | 70 | 2.10 | 19 | 1 |
| base model, the same 16 problems | 16 | 12,080 | 20 | 1.66 | 5 | |
| checkpoint, 16 problems | 16 | 29,791 | 79 | 2.65 | 11 | 0 |
| checkpoint, tokens 0 to 1,024 | 16 | 15,455 | 52 | 3.36 | | 0 |
| checkpoint, tokens 1,024 to 2,048 | 16 | 14,336 | 27 | 1.88 | | 0 |

On the same 16 problems the checkpoint writes 2.65 doubt phrases per 1,000 tokens against the base model's 1.66. The
difference is +1.00 [-0.73, +2.69] (bootstrap over problems), a ratio of 1.6 [0.7, 5.3], so a higher rate per token
is possible and not shown. None of the checkpoint's 79 doubt phrases is an exact repeat. The premise audit counted
31 doubt phrases per refusal against 3.6, a ratio of 8.6, in responses about nine times longer. A rate per token
between 1 and 1.6 times the base model's leaves length as the main reason for the larger count.

Limits of this count: 16 responses, 14 of them cut at 2,048 tokens while the checkpoint's mean response is about
8,000, so loops that start later are not seen; the repeat test is strict (an exact 12-token match); the base model's
responses were cut at 1,024 tokens; and the audit's 31 is counted on finished refusals, which this count cannot
identify.
