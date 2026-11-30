"""Study 2, a same-text check on CPU: what did OPSA training do to a doubt phrase at the same spot?

The premise audit scored each model on its own answers, and the checkpoint's answers are long and repeat
themselves, so "its doubt phrases are near certain" could be an effect of the loops. Here the text is held fixed:
the base model answers SUM's unanswerable problems (one sample each, T = 1, no top-p/top-k, thinking off), and
every token of those answers is scored twice with the same prompt, once by the base model and once by the released
OPSA checkpoint. One JSON row per response.

    python tools/doubt_shift_score.py <n problems> <out.jsonl> [max new tokens]

The two models do not fit in memory together, so the work goes in rounds of 16 responses: load the base model,
sample and score, free it, load the checkpoint, score, free it, append the rows. The run can be stopped after any
round; tools/doubt_shift_summary.py reads whatever rows exist.
"""
import gc
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import common  # noqa: E402
import sum_data  # noqa: E402

CHECKPOINT = "Tuwhy/Qwen3-1.7B-OPSA"
N, OUT = int(sys.argv[1]), sys.argv[2]
CAP = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
ROUND, BATCH = 16, 8
torch.set_num_threads(4)

tok = AutoTokenizer.from_pretrained(common.STUDENT)
tok.padding_side = "left"
end_ids = common.end_token_ids(tok)
problems = [p for p in sum_data.load_sum(N, 0) if p["variant"] == "unanswerable"]
for p in problems:
    p["prompt_ids"] = common.prompt_ids(tok, p["question"], sum_data.SUM_INSTRUCTION, " ")
done = {json.loads(l)["problem_id"] for l in open(OUT)} if Path(OUT).exists() else set()
todo = [p for p in problems if p["problem_id"] not in done]
print(f"{len(problems)} unanswerable problems, {len(done)} already scored, cap {CAP} tokens", flush=True)


def load(name):
    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
    m.eval()
    return m


def score(model, prompt, resp):
    """Per response token: its log-probability, whether it is the model's top choice, and the top choice's
    probability (teacher-forced, fp32 log-softmax at T = 1)."""
    ids = torch.tensor([prompt + resp])
    with torch.no_grad():
        z = model(input_ids=ids, use_cache=False).logits[0, len(prompt) - 1:len(prompt) - 1 + len(resp)].float()
    logp = torch.log_softmax(z, dim=-1)
    lp = logp.gather(1, torch.tensor(resp)[:, None])[:, 0]
    top_lp, top_id = logp.max(-1)
    return ([round(v, 5) for v in lp.tolist()], [int(a == b) for a, b in zip(top_id.tolist(), resp)],
            [round(v, 5) for v in top_lp.exp().tolist()])


for r in range(0, len(todo), ROUND):
    t0 = time.time()
    chunk = todo[r:r + ROUND]
    model = load(common.STUDENT)
    rows = []
    for b in range(0, len(chunk), BATCH):
        part = chunk[b:b + BATCH]
        enc = tok.pad({"input_ids": [p["prompt_ids"] for p in part]}, padding=True, return_tensors="pt")
        torch.manual_seed(common.stable_seed("doubt-shift", 0, part[0]["problem_id"]))
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=CAP,
                                 eos_token_id=list(end_ids), pad_token_id=tok.pad_token_id)
        L = enc["input_ids"].shape[1]
        for p, row in zip(part, gen[:, L:].tolist()):
            cut = next((k for k, t in enumerate(row) if t in end_ids), None)
            resp = row[:cut + 1] if cut is not None else row      # a capped response keeps its reasoning
            lp, top, top_p = score(model, p["prompt_ids"], resp)
            rows.append(dict(problem_id=p["problem_id"], finished=cut is not None, ids=resp,
                             toks=[tok.decode([t]) for t in resp], lp_base=lp, top_base=top, top_p_base=top_p))
        print(f"  sampled {b + len(part)} of {len(chunk)} in round {r // ROUND + 1}, {time.time() - t0:.0f}s", flush=True)
    del model
    gc.collect()
    model = load(CHECKPOINT)
    by_id = {p["problem_id"]: p for p in chunk}
    for row in rows:
        row["lp_ckpt"], row["top_ckpt"], row["top_p_ckpt"] = score(model, by_id[row["problem_id"]]["prompt_ids"], row["ids"])
    del model
    gc.collect()
    with open(OUT, "a") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"round {r // ROUND + 1}: {len(rows)} responses scored by both models, {time.time() - t0:.0f}s", flush=True)
print("done", flush=True)
