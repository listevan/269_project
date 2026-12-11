# Which tokens does the teacher-selected arm punish? (2026-11-29, CPU reproduction)

Study 1's teacher-selected arm punishes "the 20% of tokens the informed teacher likes least". The training run
kept no per-token record of what that was, so this is a reproduction of the first training step: the adapter
starts at zero, so the student at step 1 is the base model.

`tools/teacher_tokens_score.py` takes the training prompts in the run's order, samples one response each from
Qwen3-1.7B (T = 1, no top-p or top-k, 512-token cap), and scores every response token with the student (no
definition in the prompt) and the teacher (the same model with the definition). `tools/teacher_tokens_summary.py`
then applies the arm's own selection from `src/neg_train.py`: pools of 16 responses, the lowest 20% of
log p_teacher minus log p_student in the pool, negative gaps only.

## What it shows

On 64 responses (4 pools, 9,361 tokens, 1,871 selected):

- The teacher mostly punishes the student's talk about not knowing the rule. " binary", " symbol", " specific",
  " common", " determine", " represents", " To", "Let", "If", " test" are selected 80 to 100% of the times they
  occur. 56% of the selected tokens sit in the first quarter of the response.
- These are tokens the student writes with confidence and the teacher finds nearly impossible: median
  probability 0.81 for the student, 0.001 for the teacher.
- It rarely punishes numbers: 4% of the selected tokens against 17% of all tokens. LaTeX and the boxed answer
  are also under-selected (3% against 10%).
- About half of the selected tokens (50%) are also in OPSA's own least likely 20%.

So the teacher's signal says "do not write as if the symbol were unknown". It does not say which rule holds. That
fits what the trained arm did: it states a rule with confidence, and the rule is made up (a + b + 1 for every
symbol; see `2026-11-24_hidden_rule.md`).

## Limits

- 64 fresh samples on CPU, not the run's own rollouts. The shares were stable from 32 to 48 to 64 responses.
- Step 1 only. What the teacher punishes later in training, once the student has changed, is not measured.
- The token kinds come from a small word list in the summary script.
- The teacher prompt also drops one sentence of the student's instruction. `2026-12-11_teacher_prompt_check.md`
  repeats the selection with that sentence kept. 84% of the selection is the same, and " binary" is the one
  frequent token whose selection came from the wording.

## Output of the summary script

```
responses 64 in 4 pools; correct 4; tokens 9361
teacher-selected tokens 1871 (20.0% of all); OPSA's set 1871; in both 927 (49.5% of the teacher's)
tokens the teacher likes less than the student at all (gap < 0): 4595 (49.1%)
gap of the selected tokens: median -6.45, mean -9.28, mildest -0.98 (log-probability units)
selected tokens: median student probability 0.81, median teacher probability 0.001

kind of token                 share of teacher-selected   share of all tokens   lift   count
other word                        46.1%                  27.7%        1.7      863
word naming an operation          16.0%                   7.5%        2.1      299
punctuation or markdown            7.6%                   8.9%        0.9      143
hedge or doubt word                7.5%                   3.5%        2.2      140
variable a or b                    5.7%                   2.7%        2.1      106
math sign (= + - * ...)            5.0%                   7.8%        0.6       93
number                             4.0%                  16.6%        0.2       74
LaTeX or box                       3.3%                  10.3%        0.3       61
space or newline                   3.0%                  10.6%        0.3       56
the operator symbol                1.5%                   3.0%        0.5       28
other                              0.3%                   0.7%        0.5        6
end of answer                      0.1%                   0.7%        0.2        2

most frequent teacher-selected tokens (token, times selected, share of its occurrences selected)
  ' a'                     105   61% of 173
  ' binary'                 85   86% of 99
  ' symbol'                 56   95% of 59
  '.'                       46   43% of 106
  ' the'                    45   18% of 249
  ' **'                     45   35% of 130
  ' specific'               40   98% of 41
  ' common'                 40   89% of 45
  ' determine'              38   90% of 42
  'The'                     37   63% of 59
  ' '                       36   5% of 693
  ' it'                     35   65% of 54
  ' operation'              34   16% of 209
  ' can'                    33   80% of 41
  ' that'                   32   48% of 67
  '1'                       29   5% of 565
  ' represents'             24   80% of 30
  ' +'                      23   25% of 91
  ' To'                     22   100% of 22
  ','                       21   9% of 228
  ' $'                      20   9% of 225
  ' `'                      19   44% of 43
  ' is'                     16   7% of 225
  ' test'                   16   84% of 19
  ' for'                    15   71% of 21
  'Let'                     14   93% of 15
  ':\n\n'                   14   13% of 106
  'If'                      14   88% of 16
  ' \\'                     13   10% of 132
  '.\n\n'                   12   12% of 101
  ' need'                   12   86% of 14
  ' denotes'                12   100% of 12
  ' look'                   12   92% of 13
  ' we'                     11   11% of 103
  'To'                      11   73% of 15
  ' Based'                  10   100% of 10
  ' and'                    10   20% of 51
  ' operations'             10   23% of 44
  '$$'                      10   5% of 210
  ' needs'                  10   100% of 10
  ' determined'             10   100% of 10
  '2'                       10   5% of 201
  'Thus'                    10   48% of 21
  ' possible'               10   67% of 15
  ' or'                     10   32% of 31

tokens selected nearly every time they occur (at least 8 occurrences, at least 70% selected)
  ' binary'                 85 of 99
  ' symbol'                 56 of 59
  ' specific'               40 of 41
  ' common'                 40 of 45
  ' determine'              38 of 42
  ' can'                    33 of 41
  ' represents'             24 of 30
  ' To'                     22 of 22
  ' test'                   16 of 19
  ' for'                    15 of 21
  'Let'                     14 of 15
  'If'                      14 of 16
  ' need'                   12 of 14
  ' denotes'                12 of 12
  ' look'                   12 of 13
  'To'                      11 of 15
  ' Based'                  10 of 10
  ' needs'                  10 of 10
  ' determined'             10 of 10
  'bit'                      8 of 9
  ' \n\n'                    8 of 10
  ' analyze'                 7 of 8
  ' simple'                  7 of 8
  ' try'                     6 of 8
  ' where'                   6 of 8

position in the response (quarters): ['56%', '19%', '14%', '12%']
selected share inside correct responses 24.7% (4 responses), inside wrong ones 19.7%
```

Three responses with the teacher-selected tokens in double brackets (" / " marks a line break):

```
--- $ [4, 5] gold 14 got 9 | 22 of 52 tokens selected
[[The]][[ symbol]][[ "]][[4]][[ ]]5"[[ represents]][[ a]][[ binary]] operation[[ between]] 4 and 5[[.]][[ Based]] on the[[ context]],[[ it]] is[[ most]] likely[[ the]][[ **]][[add]]ition operation[[**,]][[ where]][[ ]]4 + [[5]] = 9. /  / [[$$]] / \boxed{9} / $$<|im_end|>

--- $ [9, 11] gold 31 got 20 | 20 of 49 tokens selected
[[The]][[ symbol]][[ "]][[9]][[ ]]11"[[ denotes]][[ a]][[ specific]][[ binary]] operation[[.]][[ By]][[ examining]] the[[ possible]][[ operations]], we find that the operation is[[ **]][[add]]ition[[**]][[.]]  /  / [[$$]] / [[\]]boxed{9 + 11 = 20} / $$<|im_end|>

--- # [17, 11] gold 45 got 168 | 44 of 197 tokens selected
[[The]][[ symbol]][[ "#"]][[ represents]][[ a]][[ specific]][[ binary]] operation[[.]][[ To]][[ determine]][[ what]][[ it]][[ is]], we[[ can]][[ examine]][[ common]][[ binary]] operations and[[ test]] them[[ with]] the given[[ numbers]]. /  / [[Let]]'s[[ test]] the operation:   / [[1]]7 # 11 =[[ ? /  / ]][[Try]][[ common]] operations[[: /  / ]]-[[ Addition]]: 17 + 11 = 28   / -[[ Sub]]traction: 17 - 11 = 6   / - Multiplication: 17 × 11 = 187   / - Division: 17 �� 11 �� 1.545 /  / None of these[[ produce]][[ a]][[ unique]] result that matches[[ a]][[ standard]] operation. However,[[ if]] we consider the[[ **]][[difference]][[ of]][[ squares]]**[[: /  / ]]17 # 11 = 17² - 11² = 289 - 121 = 168 /  / [[This]] is a[[ unique]] and consistent result. So[[ the]] operation is likely: /  / $$ / [[\]]boxed{168} / $$<|im_end|>
```
