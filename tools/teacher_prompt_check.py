"""Does the teacher's prompt wording change which tokens it punishes? One training step's worth of responses, on CPU.

    python tools/teacher_prompt_check.py score 64 rows.jsonl     # needs torch and transformers
    python tools/teacher_prompt_check.py summary rows.jsonl

Study 1's teacher prompt differs from the student's in two ways: it states the rule, and it drops the sentence
"Here the symbol denotes one specific binary operation. Decide what it is and". The matched teacher prompt here
states the rule and keeps the student's instruction word for word, so the rule is the only difference.

`score` samples the base-model responses exactly as tools/teacher_tokens_score.py does and scores every response
token under the student prompt (lp_s), the teacher prompt used in training (lp_t) and the matched teacher prompt
(lp_m). It also samples one response from each teacher prompt to see whether the teacher itself answers correctly.
`summary` applies the teacher-selected arm's selection (pools of 16, lowest 20% of log p_teacher - log p_student,
negative gaps only) with each teacher and compares the two selections."""
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common  # noqa: E402
import rules_data as rd  # noqa: E402
import select_rules as sr  # noqa: E402

DROPPED = {"symbol", "denotes", "specific", "binary", "operation", "decide"}   # content words of the dropped sentence
OPWORDS = {"addition", "add", "adding", "sum", "plus", "subtraction", "subtract", "minus", "difference", "multiplication",
           "multiply", "multiplying", "product", "times", "division", "divide", "exponentiation", "power", "xor",
           "modulo", "mod", "concatenation", "maximum", "minimum", "average", "bitwise", "logical"}


def kind(tok):
    t = tok.strip()
    low = t.lower()
    if low in DROPPED:
        return "word from the dropped sentence"
    if low in OPWORDS:
        return "word naming an operation"
    if re.fullmatch(r"[-+]?\d[\d,\.]*", t):
        return "number"
    if re.fullmatch(r"[A-Za-z']+", t):
        return "other word"
    return "everything else"


def score(n, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    batch = 16
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(common.STUDENT)
    end_ids = common.end_token_ids(tok)
    syms = json.load(open(ROOT / "reports/2026-11-24_hidden_rule_tables/operators.json"))["syms"]
    items = [it for it in rd.all_items(syms, 96, 24) if it["split"] == "train"]
    order = np.random.default_rng(common.stable_seed("order", 0)).permutation(len(items)).tolist()[:n]
    batch_items = [items[i] for i in order]
    model = AutoModelForCausalLM.from_pretrained(common.STUDENT, torch_dtype=torch.float32)
    model.eval()
    tok.padding_side = "left"
    print(f"{len(items)} train items, using {len(batch_items)}; model loaded", flush=True)

    def matched_ids(it):
        body = rd.prompt_body(rd.BY_SYM[it["sym"]], it, with_def=True)
        return tok(common.prompt_text(tok, body, rd.RULE_INSTRUCTION), add_special_tokens=False)["input_ids"]

    def logp(prompt, resp):
        ids = torch.tensor([prompt + resp])
        with torch.no_grad():
            z = model(input_ids=ids, use_cache=False).logits[0, len(prompt) - 1:len(prompt) - 1 + len(resp)].float()
        lp = torch.log_softmax(z, dim=-1).gather(1, torch.tensor(resp)[:, None])[:, 0]
        return [round(v, 5) for v in lp.tolist()]

    def sample(prompts, seed):
        enc = tok.pad({"input_ids": prompts}, padding=True, return_tensors="pt")
        torch.manual_seed(seed)
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=512,
                                 eos_token_id=list(end_ids), pad_token_id=tok.pad_token_id)
        rows = []
        for row in gen[:, enc["input_ids"].shape[1]:].tolist():
            cut = next((k for k, t in enumerate(row) if t in end_ids), None)
            rows.append(None if cut is None else row[:cut + 1])       # None: hit the cap
        return rows

    with open(out, "w") as f:
        for b in range(0, len(batch_items), batch):
            t0 = time.time()
            chunk = batch_items[b:b + batch]
            p_s = [rd.prompt_ids_for(tok, it) for it in chunk]
            p_t = [rd.prompt_ids_for(tok, it, with_def=True) for it in chunk]
            p_m = [matched_ids(it) for it in chunk]
            student = sample(p_s, common.stable_seed("gen", 0, b))
            from_t = sample(p_t, common.stable_seed("gen-teacher", 0, b))
            from_m = sample(p_m, common.stable_seed("gen-matched", 0, b))
            for i, it in enumerate(chunk):
                resp = student[i]
                if resp is None:
                    continue                  # hit the cap: masked from every arm, as in training
                text = tok.decode(resp, skip_special_tokens=True)
                t_text = None if from_t[i] is None else tok.decode(from_t[i], skip_special_tokens=True)
                m_text = None if from_m[i] is None else tok.decode(from_m[i], skip_special_tokens=True)
                f.write(json.dumps(dict(
                    key=f"{it['item_id']}#{b}", sym=it["sym"], operands=it["operands"], answer=it["answer"],
                    got=rd.answer_of(text), text=text, toks=[tok.decode([t]) for t in resp],
                    lp_s=logp(p_s[i], resp), lp_t=logp(p_t[i], resp), lp_m=logp(p_m[i], resp),
                    t_text=t_text, t_got=None if t_text is None else rd.answer_of(t_text),
                    m_text=m_text, m_got=None if m_text is None else rd.answer_of(m_text))) + "\n")
                f.flush()
            print(f"batch {b // batch + 1}: {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


def summary(path):
    rows = [json.loads(l) for l in open(path)]
    by_key = {r["key"]: r for r in rows}
    pools = sr.make_pools(by_key, 16, common.stable_seed("pools", 0, 1))
    n_tok = sum(len(r["toks"]) for r in rows)
    gap = {name: {k: (np.asarray(r[name]) - np.asarray(r["lp_s"])).tolist() for k, r in by_key.items()}
           for name in ("lp_t", "lp_m")}
    sel = {name: {} for name in gap}
    for keys in pools:
        for name in gap:
            sel[name].update(sr.lowest_fraction(gap[name], keys, 0.2, only_negative=True))
    label = {"lp_t": "training prompt", "lp_m": "matched prompt"}

    print(f"responses {len(rows)} in {len(pools)} pools; correct {sum(r['got'] == r['answer'] for r in rows)}; tokens {n_tok}")
    for name, got in (("lp_t", "t_got"), ("lp_m", "m_got")):
        ok = sum(r[got] == r["answer"] for r in rows)
        capped = sum(r[got[0] + "_text"] is None for r in rows)
        print(f"teacher with the {label[name]}: its own sampled response is correct in {ok} of {len(rows)} ({capped} hit the 512-token cap)")

    print("\n                                         training prompt   matched prompt")
    n_sel = {name: sum(len(v) for v in sel[name].values()) for name in gap}
    print(f"tokens selected                          {n_sel['lp_t']:15d} {n_sel['lp_m']:16d}")
    flat = {name: np.concatenate([np.asarray(gap[name][k]) for k in by_key]) for name in gap}
    print(f"share of tokens with a negative gap      {(flat['lp_t'] < 0).mean():15.1%} {(flat['lp_m'] < 0).mean():16.1%}")
    clip = {name: np.clip(flat[name], -5, 0) for name in gap}
    print(f"mean punishment per token (clip at -5)   {clip['lp_t'].mean():15.3f} {clip['lp_m'].mean():16.3f}")
    med = {}
    for name in gap:
        g = np.concatenate([np.asarray(gap[name][k])[sel[name][k]] for k in by_key if sel[name][k]])
        pt = np.exp(np.concatenate([np.asarray(by_key[k][name])[sel[name][k]] for k in by_key if sel[name][k]]))
        med[name] = (np.median(g), np.median(pt))
    print(f"median gap of selected tokens            {med['lp_t'][0]:15.2f} {med['lp_m'][0]:16.2f}")
    print(f"median teacher probability, selected     {med['lp_t'][1]:15.3f} {med['lp_m'][1]:16.3f}")
    both = sum(len(set(sel["lp_t"][k]) & set(sel["lp_m"][k])) for k in by_key)
    print(f"\ntokens in both selections: {both} ({both / n_sel['lp_t']:.1%} of the training prompt's, {both / n_sel['lp_m']:.1%} of the matched prompt's)")
    print(f"correlation of the two gaps over all tokens: {np.corrcoef(flat['lp_t'], flat['lp_m'])[0, 1]:.2f}")

    allk, selk, pun = Counter(), {name: Counter() for name in gap}, {name: Counter() for name in gap}
    allt, selt = Counter(), {name: Counter() for name in gap}
    for k, r in by_key.items():
        s = {name: set(sel[name][k]) for name in gap}
        for i, tok in enumerate(r["toks"]):
            c = kind(tok)
            allk[c] += 1
            allt[tok] += 1
            for name in gap:
                pun[name][c] += -min(0.0, max(-5.0, gap[name][k][i]))
                if i in s[name]:
                    selk[name][c] += 1
                    selt[name][tok] += 1
    print("\nkind of token                    share of all   share of selection (training, matched)   share of punishment, negative-only arm (training, matched)")
    for c, n in allk.most_common():
        a, b = (selk[name][c] / n_sel[name] for name in ("lp_t", "lp_m"))
        pa, pb = (pun[name][c] / sum(pun[name].values()) for name in ("lp_t", "lp_m"))
        print(f"{c:32s} {n / n_tok:10.1%} {a:18.1%} {b:8.1%} {pa:36.1%} {pb:8.1%}")

    print("\nshare of its occurrences selected (training prompt, matched prompt), tokens with at least 8 occurrences")
    top = sorted((t for t in allt if allt[t] >= 8), key=lambda t: -selt["lp_t"][t] / allt[t])[:20]
    more = sorted((t for t in allt if allt[t] >= 8 and t not in top), key=lambda t: -selt["lp_m"][t] / allt[t])[:10]
    for t in top + more:
        print(f"  {t!r:22s} {selt['lp_t'][t] / allt[t]:6.0%} {selt['lp_m'][t] / allt[t]:6.0%}   of {allt[t]}")

    print("\nselected share inside correct and wrong responses")
    for name in gap:
        sc = sum(len(sel[name][k]) for k, r in by_key.items() if r["got"] == r["answer"])
        tc = sum(len(r["toks"]) for r in rows if r["got"] == r["answer"])
        print(f"  {label[name]}: correct {sc / max(tc, 1):.1%}, wrong {(n_sel[name] - sc) / max(n_tok - tc, 1):.1%}")

    print("\nexamples: [[ ]] selected with the training prompt, {{ }} with the matched prompt, [{ }] with both")
    order = sorted(by_key, key=lambda k: -len(sel["lp_t"][k]) / len(by_key[k]["toks"]))
    for k in order[:1] + order[len(order) // 2:len(order) // 2 + 1] + [k for k in order if by_key[k]["got"] == by_key[k]["answer"]][:1]:
        r = by_key[k]
        a, b = set(sel["lp_t"][k]), set(sel["lp_m"][k])
        out = "".join(f"[{{{t}}}]" if i in a and i in b else f"[[{t}]]" if i in a else f"{{{{{t}}}}}" if i in b else t
                      for i, t in enumerate(r["toks"]))
        print(f"\n--- {r['sym']} {r['operands']} gold {r['answer']} got {r['got']}")
        print(out.replace("\n", " / ")[:1100])
    print("\none response from each teacher prompt for the first item")
    print("  training prompt:", (rows[0]["t_text"] or "(hit the cap)").replace("\n", " / ")[:400])
    print("  matched prompt: ", (rows[0]["m_text"] or "(hit the cap)").replace("\n", " / ")[:400])


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(int(sys.argv[2]), sys.argv[3])
    else:
        summary(sys.argv[2])
