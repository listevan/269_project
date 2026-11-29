"""Which tokens does the teacher-selected arm pick? One training step's worth of base-model responses, on CPU.

    python tools/teacher_tokens_score.py 64 rows.jsonl      # needs torch and transformers; about 5 minutes per 16 responses
    python tools/teacher_tokens_summary.py rows.jsonl

Mirrors src/neg_train.py at step 1 (the LoRA adapter starts at zero, so the student is the base model): the same
train prompts in the same order, one sampled response each (T = 1, no top-p/top-k, 512-token cap), the student's and
the informed teacher's log-probability of every response token. Writes one JSON row per kept response."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common  # noqa: E402
import rules_data as rd  # noqa: E402

N, OUT = int(sys.argv[1]), sys.argv[2]
BATCH = 16
torch.set_num_threads(4)
tok = AutoTokenizer.from_pretrained(common.STUDENT)
end_ids = common.end_token_ids(tok)
syms = json.load(open(ROOT / "reports/2026-11-24_hidden_rule_tables/operators.json"))["syms"]
items = [it for it in rd.all_items(syms, 96, 24) if it["split"] == "train"]
order = np.random.default_rng(common.stable_seed("order", 0)).permutation(len(items)).tolist()[:N]
batch_items = [items[i] for i in order]
model = AutoModelForCausalLM.from_pretrained(common.STUDENT, torch_dtype=torch.float32)
model.eval()
print(f"{len(items)} train items, using {len(batch_items)}; model loaded", flush=True)


def score(prompt, resp):
    ids = torch.tensor([prompt + resp])
    with torch.no_grad():
        z = model(input_ids=ids, use_cache=False).logits[0, len(prompt) - 1:len(prompt) - 1 + len(resp)].float()
    logp = torch.log_softmax(z, dim=-1)
    lp = logp.gather(1, torch.tensor(resp)[:, None])[:, 0]
    ent = -(logp.exp() * logp).sum(-1)
    return [round(v, 5) for v in lp.tolist()], [round(v, 5) for v in ent.tolist()]


tok.padding_side = "left"
done = 0
with open(OUT, "w") as f:
    for b in range(0, len(batch_items), BATCH):
        t0 = time.time()
        chunk = batch_items[b:b + BATCH]
        prompts = [rd.prompt_ids_for(tok, it) for it in chunk]
        enc = tok.pad({"input_ids": prompts}, padding=True, return_tensors="pt")
        torch.manual_seed(common.stable_seed("gen", 0, b))
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=512,
                                 eos_token_id=list(end_ids), pad_token_id=tok.pad_token_id)
        L = enc["input_ids"].shape[1]
        t_gen = time.time() - t0
        for it, p, row in zip(chunk, prompts, gen[:, L:].tolist()):
            cut = next((k for k, t in enumerate(row) if t in end_ids), None)
            if cut is None:
                continue                      # hit the cap: masked from every arm, as in training
            resp = row[:cut + 1]
            text = tok.decode(resp, skip_special_tokens=True)
            lp_s, ent_s = score(p, resp)
            lp_t, _ = score(rd.prompt_ids_for(tok, it, with_def=True), resp)
            f.write(json.dumps(dict(key=f"{it['item_id']}#{b}", sym=it["sym"], operands=it["operands"], answer=it["answer"],
                                    got=rd.answer_of(text), text=text, ids=resp,
                                    toks=[tok.decode([t]) for t in resp], lp_s=lp_s, ent_s=ent_s, lp_t=lp_t)) + "\n")
            f.flush()
            done += 1
        print(f"batch {b // BATCH + 1}: generated in {t_gen:.0f}s, total {time.time() - t0:.0f}s, kept so far {done}", flush=True)
print("done", flush=True)
