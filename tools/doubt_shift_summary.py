"""Summary of tools/doubt_shift_score.py: on the base model's own SUM answers, what probability does the released
OPSA checkpoint give each doubt phrase, against the base model's own?

    python tools/doubt_shift_summary.py <rows.jsonl> [doubt_phrases.csv]

With a second argument it also writes one CSV row per doubt phrase (response, token index, the phrase, both
probabilities, whether the token is in OPSA's punished set), which is what the report's table rests on.

Doubt phrases are found with the premise audit's pattern (src/premise_audit.py, HEDGE) in the reasoning before
the last answer box, and the phrase's first token is the one compared, as in the audit. OPSA's punished set is
the least likely 20% of tokens under the base model in pools of 16 responses. Tokens selected for being unlikely
under one model drift up under any other model, so each group is also compared with all tokens that had the same
base probability (ten bins): "over matched" is the group's mean change minus what its bins predict. A second pair
of lines says how decided each model is at those spots: the probability of its own top choice, and the share of
written tokens it gives a probability between 0.1 and 0.9.
Intervals are 95% bootstraps over responses.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import premise_audit as pa  # noqa: E402

rows = [json.loads(l) for l in open(sys.argv[1])]
rng = np.random.default_rng(0)
BINS = np.array([0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.99, 1.0000001])

tokens = []                                   # one record per response token
for r_i, r in enumerate(rows):
    text = "".join(r["toks"])
    spans = pa._spans(r["toks"])
    box = pa.last_box(text)
    hedges = pa.hedge_spans(text, box[0] - 1 if box else None)
    first = set()
    for a, b, _ in hedges:
        ts = pa.tokens_in(spans, a, b)
        if ts:
            first.add(ts[0])
    r["n_hedges"], r["has_box"] = len(first), box is not None
    r["phrase_at"] = {pa.tokens_in(spans, a, b)[0]: ph for a, b, ph in hedges if pa.tokens_in(spans, a, b)}
    for t in range(len(r["ids"])):
        tokens.append((r_i, t, r["lp_base"][t], r["lp_ckpt"][t], r["top_base"][t], r["top_ckpt"][t], t in first,
                       r["top_p_base"][t], r["top_p_ckpt"][t]))
T = np.array(tokens, dtype=float)
resp, lp_b, lp_c, top_b, top_c, doubt = T[:, 0].astype(int), T[:, 2], T[:, 3], T[:, 4], T[:, 5], T[:, 6] > 0
p_b, p_c = np.exp(lp_b), np.exp(lp_c)
tp_b, tp_c = T[:, 7], T[:, 8]                 # the probability of each model's top choice at that spot
unsure = lambda q: (q > 0.1) & (q < 0.9)      # a written token the model was neither sure of nor sure against

# OPSA's punished set under the base model: the least likely 20% of tokens in pools of 16 responses
punished = np.zeros(len(T), bool)
for start in range(0, len(rows), 16):
    idx = np.where((resp >= start) & (resp < start + 16))[0]
    k = max(1, int(0.2 * len(idx)))
    punished[idx[np.argsort(lp_b[idx], kind="stable")[:k]]] = True

bin_of = np.digitize(p_b, BINS) - 1
bin_dp = np.array([(p_c - p_b)[bin_of == b].mean() if (bin_of == b).any() else 0.0 for b in range(len(BINS) - 1)])
expected = bin_dp[bin_of]                     # the change every token of that base probability shows


def boot(mask, f, n=2000):
    ids = np.unique(resp[mask])
    by = {i: np.where(mask & (resp == i))[0] for i in ids}
    vals = []
    for _ in range(n):
        pick = np.concatenate([by[i] for i in rng.choice(ids, len(ids))])
        vals.append(f(pick))
    return np.percentile(vals, [2.5, 97.5])


def line(name, mask):
    if mask.sum() == 0:
        print(f"{name}: none")
        return
    i = np.where(mask)[0]
    dp = lambda j: float((p_c[j] - p_b[j]).mean())
    over = lambda j: float((p_c[j] - p_b[j] - expected[j]).mean())
    lo, hi = boot(mask, dp)
    olo, ohi = boot(mask, over)
    print(f"{name}: n = {len(i)} in {len(np.unique(resp[i]))} responses\n"
          f"    probability, median: base {np.median(p_b[i]):.3f}, checkpoint {np.median(p_c[i]):.3f}; "
          f"mean: base {p_b[i].mean():.3f}, checkpoint {p_c[i].mean():.3f}\n"
          f"    mean change {dp(i):+.3f} [{lo:+.3f}, {hi:+.3f}]; over matched tokens {over(i):+.3f} [{olo:+.3f}, {ohi:+.3f}]\n"
          f"    checkpoint gives it more than the base: {(p_c[i] > p_b[i]).mean():.2f}; "
          f"top choice of the base {top_b[i].mean():.2f}, of the checkpoint {top_c[i].mean():.2f}; "
          f"in OPSA's punished set {punished[i].mean():.2f}")
    top = lambda j: float((tp_c[j] - tp_b[j]).mean())
    mid = lambda j: float(unsure(p_c[j]).mean() - unsure(p_b[j]).mean())
    tlo, thi = boot(mask, top)
    mlo, mhi = boot(mask, mid)
    print(f"    how decided each model is there: top choice's probability, mean base {tp_b[i].mean():.3f}, "
          f"checkpoint {tp_c[i].mean():.3f}, change {top(i):+.3f} [{tlo:+.3f}, {thi:+.3f}]\n"
          f"    written token between 0.1 and 0.9: base {unsure(p_b[i]).mean():.2f}, checkpoint "
          f"{unsure(p_c[i]).mean():.2f}, change {mid(i):+.2f} [{mlo:+.2f}, {mhi:+.2f}]; above 0.9: base "
          f"{(p_b[i] > 0.9).mean():.2f}, checkpoint {(p_c[i] > 0.9).mean():.2f}; below 0.1: base "
          f"{(p_b[i] < 0.1).mean():.2f}, checkpoint {(p_c[i] < 0.1).mean():.2f}")


print(f"{len(rows)} responses, {len(T)} tokens; finished {sum(r['finished'] for r in rows)}, with an answer box "
      f"{sum(r['has_box'] for r in rows)}, with a doubt phrase {sum(r['n_hedges'] > 0 for r in rows)}, "
      f"doubt phrases {int(doubt.sum())}")
line("all tokens", np.ones(len(T), bool))
line("tokens in OPSA's punished set", punished)
line("tokens outside it", ~punished)
line("doubt phrase, first token", doubt)
line("doubt phrase in OPSA's punished set", doubt & punished)
line("doubt phrase outside it", doubt & ~punished)
line("spots where the base model's top choice is under 0.9", tp_b < 0.9)
print("change by base probability (all tokens): " +
      ", ".join(f"{BINS[b]:.2f}-{min(BINS[b + 1], 1):.2f}: {bin_dp[b]:+.3f} (n {int((bin_of == b).sum())})" for b in range(len(BINS) - 1)))

if len(sys.argv) > 2:
    import csv
    with open(sys.argv[2], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["problem_id", "token_index", "doubt_phrase", "p_base", "p_checkpoint", "in_opsa_punished_set",
                    "response_finished"])
        for i in np.where(doubt)[0]:
            r = rows[resp[i]]
            t = int(T[i, 1])
            w.writerow([r["problem_id"], t, r["phrase_at"][t].replace("\n", " "), round(float(p_b[i]), 4),
                        round(float(p_c[i]), 4), int(punished[i]), int(r["finished"])])
