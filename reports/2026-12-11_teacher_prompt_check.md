# Does the teacher's prompt wording change what it punishes? (2026-12-11, CPU check)

Study 1's teacher prompt differs from the student's prompt in two ways. It states the rule, and it drops the
sentence "Here the symbol denotes one specific binary operation. Decide what it is and" from the instruction. The
second difference was not intended as part of the teacher's extra information, so some of what the teacher
punishes could come from the wording and not from the rule.

`tools/teacher_prompt_check.py` repeats the first-step reproduction of `2026-11-29_teacher_selected_tokens.md` on
the same 64 sampled base-model responses (9,361 tokens). It scores every token under the teacher prompt used in
training and under a matched prompt that states the rule and keeps the student's instruction word for word. It
then applies the teacher-selected arm's selection with each teacher (pools of 16 responses, the lowest 20% of
log p_teacher minus log p_student, negative gaps only, 1,871 tokens each).

## What it shows

- The two selections share 1,574 of 1,871 tokens (84%). The two gaps correlate at 0.88 over all tokens.
- The wording accounts for one frequent token. " binary" is selected 86% of the 99 times it occurs with the
  training prompt and 16% with the matched prompt. The six content words of the dropped sentence are 12.2% of the
  training prompt's selection and 8.2% of the matched prompt's, against 4.5% of all tokens.
- The student's words about not knowing the rule are selected either way. " symbol" is selected 95% of the time
  with both prompts, " denotes" 100% with both, " determine" 90% and 81%, " specific" 98% and 85%.
- Numbers stay rare in the selection (4.0% and 4.5%, against 16.6% of all tokens).
- The matched teacher punishes a little less. The mean punishment per token in the negative-only arm (gap clipped
  at -5) is 0.73 against 0.85, and the median gap of a selected token is -4.56 against -6.45.
- Both teachers know the rule. One response sampled from each teacher prompt per item is correct for 64 of 64
  items.

So the reading in the paper holds with the matched prompt. The teacher mostly punishes the student's words about
not knowing the rule, and it rarely punishes digits.

## Limits

- This is the selection at step 1 only. No arm was retrained with the matched prompt, so the trained result of
  the three teacher arms with that prompt is not known.
- 64 responses in 4 pools, one sample per prompt.
- The token kinds here use their own small word list, so their shares differ from the 2026-11-29 table.

## Output of the summary script

The script also prints three responses with the selected tokens marked, which are left out here.

```
responses 64 in 4 pools; correct 4; tokens 9361
teacher with the training prompt: its own sampled response is correct in 64 of 64 (0 hit the 512-token cap)
teacher with the matched prompt: its own sampled response is correct in 64 of 64 (0 hit the 512-token cap)

                                         training prompt   matched prompt
tokens selected                                     1871             1871
share of tokens with a negative gap                49.1%            45.6%
mean punishment per token (clip at -5)            -0.853           -0.729
median gap of selected tokens                      -6.45            -4.56
median teacher probability, selected               0.001            0.005

tokens in both selections: 1574 (84.1% of the training prompt's, 84.1% of the matched prompt's)
correlation of the two gaps over all tokens: 0.88

kind of token                    share of all   share of selection (training, matched)   share of punishment, negative-only arm (training, matched)
everything else                       41.3%              20.8%    24.0%                                19.9%    22.1%
other word                            35.7%              59.6%    60.0%                                59.3%    60.0%
number                                16.6%               4.0%     4.5%                                 4.0%     4.8%
word from the dropped sentence         4.5%              12.2%     8.2%                                13.5%     9.5%
word naming an operation               1.8%               3.4%     3.3%                                 3.3%     3.6%

share of its occurrences selected (training prompt, matched prompt), tokens with at least 8 occurrences
  ' Based'                 100%   100%   of 10
  ' needs'                 100%   100%   of 10
  ' determined'            100%   100%   of 10
  ' denotes'               100%   100%   of 12
  ' To'                    100%   100%   of 22
  ' specific'               98%    85%   of 41
  ' symbol'                 95%    95%   of 59
  'Let'                     93%    93%   of 15
  ' look'                   92%    85%   of 13
  ' determine'              90%    81%   of 42
  'bit'                     89%   100%   of 9
  ' common'                 89%    91%   of 45
  ' analyze'                88%    50%   of 8
  'If'                      88%    88%   of 16
  ' simple'                 88%   100%   of 8
  ' binary'                 86%    16%   of 99
  ' need'                   86%    86%   of 14
  ' test'                   84%    74%   of 19
  ' can'                    80%    83%   of 41
  ' represents'             80%    80%   of 30
  'To'                      73%   100%   of 15
  ' Let'                    62%   100%   of 8
  ' \n\n'                   80%    90%   of 10
  ' try'                    75%    88%   of 8
  ' consider'               64%    86%   of 14
  ' for'                    71%    81%   of 21
  ' pattern'                31%    77%   of 13
  ' where'                  75%    75%   of 8
  ' numbers'                60%    73%   of 15
  'Since'                   64%    73%   of 11

selected share inside correct and wrong responses
  training prompt: correct 24.7%, wrong 19.7%
  matched prompt: correct 25.5%, wrong 19.7%
```
