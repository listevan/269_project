"""What the teacher-selected rule picks, on the scored base responses (rows.jsonl from score.py).

Selection exactly as src/neg_train.py's `advantages` does it for arm teacher_sel: pools of 16 responses, the lowest
20% of (log p_teacher - log p_student) in the pool, negative gaps only. OPSA's own selection (lowest 20% of the
student's log-probability) is computed on the same pools for comparison."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import common  # noqa: E402
import select_rules as sr  # noqa: E402

rows = [json.loads(l) for l in open(sys.argv[1])]
by_key = {r["key"]: r for r in rows}
pools = sr.make_pools(by_key, 16, common.stable_seed("pools", 0, 1))
gap = {k: (np.asarray(r["lp_t"]) - np.asarray(r["lp_s"])).tolist() for k, r in by_key.items()}
lp_s = {k: r["lp_s"] for k, r in by_key.items()}
sel_t, sel_o = {}, {}
for keys in pools:
    sel_t.update(sr.lowest_fraction(gap, keys, 0.2, only_negative=True))
    sel_o.update(sr.lowest_fraction(lp_s, keys, 0.2))


def kind(tok, r):
    t = tok.strip()
    if tok in ("<|im_end|>", "<|endoftext|>"):
        return "end of answer"
    if t == "":
        return "space or newline"
    if t == r["sym"] or r["sym"] in t or "\ufffd" in tok:     # a symbol split over two tokens decodes to U+FFFD
        return "the operator symbol"
    if re.fullmatch(r"[-+]?\d[\d,\.]*", t):
        return "number"
    if re.fullmatch(r"[a-z]", t) and t in ("a", "b"):
        return "variable a or b"
    if re.search(r"boxed|\\|\$|\{|\}|\^|_", t):
        return "LaTeX or box"
    if re.fullmatch(r"[=+\-*/×·()\[\]<>|]+", t):
        return "math sign (= + - * ...)"
    low = t.lower()
    if low in OPWORDS:
        return "word naming an operation"
    if low in HEDGE:
        return "hedge or doubt word"
    if re.fullmatch(r"[A-Za-z']+", t):
        return "other word"
    if re.fullmatch(r"[\.,:;!?\"'`*#\-–—]+", t):
        return "punctuation or markdown"
    return "other"


OPWORDS = {"addition", "add", "adding", "sum", "plus", "subtraction", "subtract", "minus", "difference", "multiplication",
           "multiply", "multiplying", "product", "times", "division", "divide", "exponentiation", "power", "xor",
           "modulo", "mod", "concatenation", "maximum", "minimum", "average", "and", "or", "bitwise", "logical",
           "operation", "operator", "symbol", "denotes", "represents", "defined", "definition", "binary"}
HEDGE = {"assume", "assuming", "likely", "probably", "perhaps", "might", "may", "could", "possibly", "typically",
         "commonly", "usually", "often", "seems", "appears", "interpret", "interpreted", "interpretation", "guess",
         "unclear", "ambiguous", "however", "but", "since", "if", "wait", "actually", "context", "standard", "not",
         "no", "without", "unknown", "specific", "given", "provided"}

n_tok = sum(len(r["ids"]) for r in rows)
n_sel = sum(len(v) for v in sel_t.values())
n_opsa = sum(len(v) for v in sel_o.values())
both = sum(len(set(sel_t[k]) & set(sel_o[k])) for k in by_key)
correct = {k: (r["got"] == r["answer"]) for k, r in by_key.items()}
print(f"responses {len(rows)} in {len(pools)} pools; correct {sum(correct.values())}; tokens {n_tok}")
print(f"teacher-selected tokens {n_sel} ({n_sel / n_tok:.1%} of all); OPSA's set {n_opsa}; in both {both} ({both / n_sel:.1%} of the teacher's)")
neg = sum(int((np.asarray(g) < 0).sum()) for g in gap.values())
print(f"tokens the teacher likes less than the student at all (gap < 0): {neg} ({neg / n_tok:.1%})")
g_sel = np.concatenate([np.asarray(gap[k])[sel_t[k]] for k in by_key if sel_t[k]])
print(f"gap of the selected tokens: median {np.median(g_sel):.2f}, mean {g_sel.mean():.2f}, mildest {g_sel.max():.2f} (log-probability units)")
pt = np.exp(np.concatenate([np.asarray(by_key[k]['lp_t'])[sel_t[k]] for k in by_key if sel_t[k]]))
ps = np.exp(np.concatenate([np.asarray(by_key[k]['lp_s'])[sel_t[k]] for k in by_key if sel_t[k]]))
print(f"selected tokens: median student probability {np.median(ps):.2f}, median teacher probability {np.median(pt):.3f}")

# kinds
allk, selk = Counter(), Counter()
for k, r in by_key.items():
    s = set(sel_t[k])
    for i, tok in enumerate(r["toks"]):
        c = kind(tok, r)
        allk[c] += 1
        if i in s:
            selk[c] += 1
print("\nkind of token                 share of teacher-selected   share of all tokens   lift   count")
for c, n in selk.most_common():
    print(f"{c:28s} {n / n_sel:10.1%} {allk[c] / n_tok:22.1%} {n / n_sel / (allk[c] / n_tok):10.1f} {n:8d}")

# most frequent selected token strings
allt, selt = Counter(), Counter()
for k, r in by_key.items():
    s = set(sel_t[k])
    for i, tok in enumerate(r["toks"]):
        allt[tok] += 1
        if i in s:
            selt[tok] += 1
print("\nmost frequent teacher-selected tokens (token, times selected, share of its occurrences selected)")
for tok, n in selt.most_common(45):
    print(f"  {tok!r:22s} {n:5d}   {n / allt[tok]:.0%} of {allt[tok]}")
print("\ntokens selected nearly every time they occur (at least 8 occurrences, at least 70% selected)")
for tok, n in sorted(selt.items(), key=lambda kv: -kv[1]):
    if allt[tok] >= 8 and n / allt[tok] >= 0.7:
        print(f"  {tok!r:22s} {n:5d} of {allt[tok]}")

# where in the response
pos = np.concatenate([np.asarray(sel_t[k]) / max(1, len(by_key[k]["ids"]) - 1) for k in by_key if sel_t[k]])
print("\nposition in the response (quarters):", [f"{((pos >= a) & (pos < b + (b == 1.0))).mean():.0%}" for a, b in ((0, .25), (.25, .5), (.5, .75), (.75, 1.0))])
sc = sum(len(sel_t[k]) for k in by_key if correct[k]); tc = sum(len(by_key[k]["ids"]) for k in by_key if correct[k])
sw = n_sel - sc; tw_ = n_tok - tc
print(f"selected share inside correct responses {sc / max(tc, 1):.1%} ({sum(correct.values())} responses), inside wrong ones {sw / max(tw_, 1):.1%}")

# examples: selected tokens in [[ ]]
print("\nexamples (teacher-selected tokens in [[ ]])")
order = sorted(by_key, key=lambda k: -len(sel_t[k]) / len(by_key[k]["ids"]))
picks = order[:2] + order[len(order) // 2:len(order) // 2 + 2] + [k for k in order if correct[k]][:1]
for k in picks:
    r = by_key[k]; s = set(sel_t[k])
    out = "".join(f"[[{t}]]" if i in s else t for i, t in enumerate(r["toks"]))
    print(f"\n--- {r['sym']} {r['operands']} gold {r['answer']} got {r['got']} | {len(s)} of {len(r['ids'])} tokens selected")
    print(out.replace("\n", " / ")[:1100])
