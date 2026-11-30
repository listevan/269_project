"""Study 2, a CPU check: how often does a model write a doubt phrase in its own responses, and how many are repeats?

    python tools/doubt_own_responses.py generate <model> <n problems> <out.jsonl> [max new tokens]
    python tools/doubt_own_responses.py count <label>=<rows.jsonl> [<label>=<rows.jsonl> ...]

`generate` samples one response per problem (T = 1, no top-p/top-k, thinking off) for the first n of the 48 SUM
problems that tools/doubt_shift_score.py uses, in batches of 8, and appends one JSON row per response as each batch
finishes. `count` reads such files (or the rows of doubt_shift_score.py, which hold the base model's responses) and
prints, per file: doubt phrases per response and per 1,000 tokens, by position in the response, and the share that
are repeats. A doubt phrase is a repeat when the 12 tokens ending at its first token already occurred earlier in the
same response.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

NGRAM = 12


def generate(model_name, n, out, cap):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import common
    import sum_data

    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(common.STUDENT)
    tok.padding_side = "left"
    end_ids = common.end_token_ids(tok)
    problems = [p for p in sum_data.load_sum(48, 0) if p["variant"] == "unanswerable"][:n]
    done = {json.loads(l)["problem_id"] for l in open(out)} if Path(out).exists() else set()
    todo = [p for p in problems if p["problem_id"] not in done]
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()
    print(f"{model_name}: {len(todo)} problems to sample, cap {cap} tokens", flush=True)
    for b in range(0, len(todo), 8):
        t0 = time.time()
        part = todo[b:b + 8]
        prompts = [common.prompt_ids(tok, p["question"], sum_data.SUM_INSTRUCTION, " ") for p in part]
        enc = tok.pad({"input_ids": prompts}, padding=True, return_tensors="pt")
        torch.manual_seed(common.stable_seed("doubt-own", 0, part[0]["problem_id"]))
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=cap,
                                 eos_token_id=list(end_ids), pad_token_id=tok.pad_token_id)
        L = enc["input_ids"].shape[1]
        with open(out, "a") as f:
            for p, row in zip(part, gen[:, L:].tolist()):
                cut = next((k for k, t in enumerate(row) if t in end_ids), None)
                resp = row[:cut + 1] if cut is not None else row
                f.write(json.dumps(dict(problem_id=p["problem_id"], finished=cut is not None, ids=resp,
                                        toks=[tok.decode([t]) for t in resp])) + "\n")
        print(f"  batch {b // 8 + 1}: {len(part)} responses in {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


def count(specs):
    import premise_audit as pa

    for spec in specs:
        label, path = spec.split("=", 1)
        rows = [json.loads(l) for l in open(path)]
        n_tok, firsts, repeats, by_k = 0, 0, 0, {}
        with_doubt, per_resp = 0, []
        for r in rows:
            ids, text, spans = r["ids"], "".join(r["toks"]), pa._spans(r["toks"])
            box = pa.last_box(text)
            ts = sorted({pa.tokens_in(spans, a, b)[0] for a, b, _ in pa.hedge_spans(text, box[0] - 1 if box else None)
                         if pa.tokens_in(spans, a, b)})
            seen = {}
            for i in range(NGRAM, len(ids) + 1):          # where each 12-token window first ends
                seen.setdefault(tuple(ids[i - NGRAM:i]), i - 1)
            for t in ts:
                rep = t + 1 >= NGRAM and seen[tuple(ids[t + 1 - NGRAM:t + 1])] < t
                repeats += rep
                k = by_k.setdefault(t // 1024, [0, 0])
                k[0] += 1
                k[1] += rep
            n_tok += len(ids)
            firsts += len(ts)
            with_doubt += bool(ts)
            per_resp.append(len(ts))
        length = {}
        for r in rows:
            for k in range((len(r["ids"]) + 1023) // 1024):
                length[k] = length.get(k, 0) + min(1024, len(r["ids"]) - 1024 * k)
        print(f"{label}: {len(rows)} responses, {n_tok} tokens (mean {n_tok / len(rows):.0f}), finished "
              f"{sum(r['finished'] for r in rows)}, with a doubt phrase {with_doubt}")
        print(f"    doubt phrases {firsts}: {firsts / len(rows):.1f} per response, "
              f"{firsts / max(with_doubt, 1):.1f} per response that has one, {1000 * firsts / n_tok:.2f} per 1,000 tokens; "
              f"repeats {repeats} ({repeats / max(firsts, 1):.0%})")
        for k in sorted(length):
            c, rp = by_k.get(k, [0, 0])
            print(f"    tokens {1024 * k:>5} to {1024 * (k + 1):>5}: {length[k]:>6} tokens, {c:>3} doubt phrases "
                  f"({1000 * c / length[k]:.2f} per 1,000), {rp} repeats")


if __name__ == "__main__":
    if sys.argv[1] == "generate":
        generate(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 2048)
    else:
        count(sys.argv[2:])
