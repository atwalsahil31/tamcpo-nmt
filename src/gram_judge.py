"""Reviewer Q1: are the rule-generated TAM negatives grammatical Hindi?

A blind LLM judge (Qwen2.5-32B-Instruct-AWQ, as in llm_judge.py) sees single Hindi sentences, without the English
source or their origin, and says whether each is grammatical. Three kinds of sentence are mixed and shuffled:
  neg   - rule-generated TAM negatives from the training pool (what we test), stratified by rule
  pos   - the BPCC references the negatives were made from (control: should be grammatical)
  noise - the same references with random word deletions/swaps/replacements (control: mostly ungrammatical),
          as used for Sys. 3
    python gram_judge.py build                      # local -> data/gram_items.jsonl
    python gram_judge.py judge                      # Kaggle 2xT4 (make_kaggle.py --profile gram)
    python gram_judge.py report --res results_tam-gram-judge/outputs
"""
import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict

PROMPT = """You are a native Hindi speaker and a linguist. Decide whether the following Hindi sentence is grammatical.
Judge grammar only: verb morphology, auxiliaries, agreement (gender, number, person), case markers (including ergative ने),
postpositions and word order. Do NOT judge meaning, style, plausibility or whether it is a good translation of anything.
A sentence that is well-formed but describes a different time or aspect than you might expect is still grammatical.

Sentence: {s}

Answer with JSON only: {{"error": "<the ungrammatical words, or none>", "grammatical": "yes" or "no"}}"""

PER_RULE = {"perf": 120, "pres_perf": 120, "prog": 120, "fut": 120, "imp": 26}
N_NOISE = 200


def build(a):
    from pref_train import noise  # local only (pref_train pulls in torch/peft)
    rng = random.Random(0)
    pairs = [json.loads(l) for l in open("data/tam_pairs_train.jsonl", encoding="utf-8")]
    pairs = [p for p in pairs if p.get("en_ok")]
    by = defaultdict(list)
    for p in pairs:
        by[p["rule"]].append(p)
    sample = []
    for r, n in PER_RULE.items():
        rng.shuffle(by[r])
        sample += by[r][:n]
    items = []
    for i, p in enumerate(sample):
        items.append({"kind": "neg", "rule": p["rule"], "pair": i, "s": p["neg"]})
        items.append({"kind": "pos", "rule": p["rule"], "pair": i, "s": p["pos"]})
    vocab = sorted({w for p in pairs for w in p["pos"].split()})
    nrng = random.Random(1)
    for i, p in enumerate(rng.sample(sample, N_NOISE)):
        items.append({"kind": "noise", "rule": p["rule"], "pair": -1, "s": noise(p["pos"], vocab, nrng)})
    rng.shuffle(items)
    for k, it in enumerate(items):
        it["id"] = k
    with open(a.items, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{len(items)} items -> {a.items}: {dict(Counter(i['kind'] for i in items))}")


def parse(text):
    m = re.search(r'"grammatical"\s*:\s*"(yes|no)"', text, re.I)
    if m:
        return m.group(1).lower()
    t = text.lower()
    return "no" if '"no"' in t else "yes" if '"yes"' in t else "unparsed"


def judge(a):
    os.makedirs(a.out, exist_ok=True)
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, quantization="awq" if "AWQ" in a.model else None, dtype="half",
              tensor_parallel_size=a.tp, max_model_len=2048, gpu_memory_utilization=0.85,
              max_num_seqs=64, enable_prefix_caching=True, enforce_eager=True, seed=0)
    tok = llm.get_tokenizer()
    items = [json.loads(l) for l in open(a.items, encoding="utf-8")]
    if a.limit:
        items = items[:a.limit]
    chats = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(s=it["s"][:600])}],
                                     tokenize=False, add_generation_prompt=True) for it in items]
    outs = llm.generate(chats, SamplingParams(temperature=0.0, max_tokens=96))
    with open(os.path.join(a.out, "gram_items.jsonl"), "w", encoding="utf-8") as f:
        for it, o in zip(items, outs):
            r = o.outputs[0].text
            f.write(json.dumps({**it, "judge": parse(r), "raw": r}, ensure_ascii=False) + "\n")
    report(argparse.Namespace(res=a.out))


def report(a):
    rows = [json.loads(l) for l in open(os.path.join(a.res, "gram_items.jsonl"), encoding="utf-8")]
    out = {}
    rate = lambda rs: {"n": len(rs), "grammatical_pct": round(100 * sum(r["judge"] == "yes" for r in rs) / max(1, len(rs)), 1),
                       "unparsed": sum(r["judge"] == "unparsed" for r in rs)}
    for k in ("neg", "pos", "noise"):
        rs = [r for r in rows if r["kind"] == k]
        out[k] = rate(rs)
        if k != "noise":
            out[k]["by_rule"] = {g: rate([r for r in rs if r["rule"] == g])["grammatical_pct"] for g in PER_RULE}
    # paired: negative judged ungrammatical while its own reference was judged grammatical
    pos = {r["pair"]: r["judge"] for r in rows if r["kind"] == "pos"}
    neg = {r["pair"]: r["judge"] for r in rows if r["kind"] == "neg"}
    both = [i for i in neg if i in pos]
    out["paired"] = {"n": len(both),
                     "neg_bad_pos_ok": sum(neg[i] == "no" and pos[i] == "yes" for i in both),
                     "neg_ok_pos_bad": sum(neg[i] == "yes" and pos[i] == "no" for i in both),
                     "both_bad": sum(neg[i] == "no" and pos[i] == "no" for i in both)}
    json.dump(out, open(os.path.join(a.res, "gram_report.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "judge", "report"])
    ap.add_argument("--items", default="data/gram_items.jsonl")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--res", default="results_tam-gram-judge/outputs")
    ap.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct-AWQ")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"build": build, "judge": judge, "report": report}[a.mode](a)
