"""Step 6: quality preference pairs. The SFT policy samples k translations per source, CometKiwi scores them,
best -> chosen and worst -> rejected, kept only when the score margin is large enough.

Sources: llm_track.clean_pool (same seed), slice pool[--offset:-5000]. The default offset 60000 is disjoint from
the SFT data (pool[:20000]), the TAM-negative sources (pool[20000:60000]) and the challenge set (pool[-5000:]).

Stages (comma-separated):
  sample   Llama + SFT adapter, k samples/source -> candidates.jsonl (appended per batch; resumable)
  score    CometKiwi (wmt22-cometkiwi-da) on every candidate -> candidates_scored.jsonl
  select   best/worst per source, margin filter -> quality_pairs.jsonl + quality_stats.json

    python quality_pairs.py --out outputs --adapter auto --n-sources 6000 --max-minutes 540
"""
import argparse
import glob
import json
import os
import time

import torch

HOLDOUT = 5000


def log(*a):
    print(f"[qp {time.strftime('%H:%M:%S')}]", *a, flush=True)


def first_line(g):
    lines = [l.strip() for l in g.strip().split("\n") if l.strip()]
    return lines[0] if lines else ""


@torch.no_grad()
def sample(a, sources, path):
    from llm_track import LLAMA, load_model, prompt_text, stop_ids
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["src"] for l in open(path, encoding="utf-8") if l.strip()}
        log(f"resume: {len(done)} sources already sampled")
    todo = [x for x in sources if x["src"] not in done]
    if not todo:
        return
    model, tok = load_model(LLAMA, a.adapter)
    model.eval()
    tok.padding_side = "left"
    torch.manual_seed(a.seed)
    t0, n = time.time(), 0
    with open(path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), a.bs):
            if (time.time() - t0) / 60 > a.max_minutes:
                log(f"time budget reached after {n} sources")
                break
            batch = todo[i:i + a.bs]
            enc = tok([prompt_text(tok, x["src"]) for x in batch], add_special_tokens=False,
                      padding=True, return_tensors="pt").to(model.device)
            # Cap generation length by the longest source: stops runaway samples from stalling the whole batch.
            src_len = max(len(tok(x["src"], add_special_tokens=False)["input_ids"]) for x in batch)
            gen = model.generate(**enc, do_sample=True, temperature=a.temperature, top_p=a.top_p,
                                 num_return_sequences=a.k, max_new_tokens=min(256, int(2.5 * src_len) + 16),
                                 eos_token_id=stop_ids(tok), pad_token_id=tok.pad_token_id, use_cache=True)
            outs = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for j, x in enumerate(batch):
                cands = [first_line(g) for g in outs[j * a.k:(j + 1) * a.k]]
                f.write(json.dumps({"src": x["src"], "ref": x["tgt"], "cands": cands}, ensure_ascii=False) + "\n")
            f.flush()
            n += len(batch)
            if i // a.bs % 25 == 0:
                rate = n / max(1e-9, time.time() - t0)
                log(f"sample {len(done) + n}/{len(sources)} ({rate * 60:.0f} src/min, "
                    f"eta {(len(todo) - n) / max(rate, 1e-9) / 60:.0f} min)")
    del model
    torch.cuda.empty_cache()


def score(a, cand_path, out_path):
    from comet import download_model, load_from_checkpoint
    rows = [json.loads(l) for l in open(cand_path, encoding="utf-8") if l.strip()]
    kiwi = load_from_checkpoint(download_model("Unbabel/wmt22-cometkiwi-da"))
    flat = [{"src": r["src"], "mt": c} for r in rows for c in r["cands"]]
    log(f"score: {len(rows)} sources, {len(flat)} candidates")
    t0 = time.time()
    s = kiwi.predict(flat, batch_size=a.kiwi_bs, gpus=1 if torch.cuda.is_available() else 0,
                     progress_bar=False).scores
    log(f"scored in {(time.time() - t0) / 60:.1f} min")
    k = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            r["kiwi"] = [round(x, 4) for x in s[k:k + len(r["cands"])]]
            k += len(r["cands"])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def select(a, scored_path):
    from llm_track import _script_ratio
    rows = [json.loads(l) for l in open(scored_path, encoding="utf-8") if l.strip()]
    pairs, drop = [], {"empty": 0, "all_same": 0, "low_margin": 0, "low_chosen": 0}
    for r in rows:
        c = [(s, t) for t, s in zip(r["cands"], r["kiwi"]) if t]
        if len(c) < 2:
            drop["empty"] += 1
            continue
        uniq = {t for _, t in c}
        if len(uniq) < 2:
            drop["all_same"] += 1
            continue
        (sb, best), (sw, worst) = max(c), min(c)
        if sb < a.min_chosen or _script_ratio(best, 0x900, 0x97F) < 0.8:
            drop["low_chosen"] += 1
            continue
        if sb - sw < a.margin:
            drop["low_margin"] += 1
            continue
        pairs.append({"src": r["src"], "pos": best, "neg": worst, "kiwi_pos": sb, "kiwi_neg": sw,
                      "ref": r["ref"], "rule": "quality", "n_unique": len(uniq)})
    with open(os.path.join(a.out, "quality_pairs.jsonl"), "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    margins = sorted(p["kiwi_pos"] - p["kiwi_neg"] for p in pairs)
    stats = {"sources": len(rows), "pairs": len(pairs), "dropped": drop, "margin_threshold": a.margin,
             "min_chosen": a.min_chosen,
             "mean_kiwi_pos": round(sum(p["kiwi_pos"] for p in pairs) / max(1, len(pairs)), 4),
             "mean_kiwi_neg": round(sum(p["kiwi_neg"] for p in pairs) / max(1, len(pairs)), 4),
             "margin_quartiles": [round(margins[int(q * (len(margins) - 1))], 4) for q in (0, .25, .5, .75, 1)] if margins else [],
             "mean_unique_cands": round(sum(p["n_unique"] for p in pairs) / max(1, len(pairs)), 2)}
    with open(os.path.join(a.out, "quality_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    log("select:", json.dumps(stats))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--stages", default="sample,score,select")
    ap.add_argument("--adapter", default=None, help="SFT adapter dir, or 'auto' (search /kaggle/input)")
    ap.add_argument("--candidates", default=None, help="existing candidates.jsonl to resume/score (default <out>/)")
    ap.add_argument("--n-sources", type=int, default=6000)
    ap.add_argument("--offset", type=int, default=60000)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--bs", type=int, default=8, help="sources per generate call (bs*k sequences)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-minutes", type=float, default=540, help="sampling budget; leaves time for scoring")
    ap.add_argument("--kiwi-bs", type=int, default=64)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--min-chosen", type=float, default=0.6)
    ap.add_argument("--source", default="bpcc")
    ap.add_argument("--bpcc-subsets", default="bpcc-seed-latest")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    stages = a.stages.split(",")
    log("args:", vars(a))

    cand = os.path.join(a.out, "candidates.jsonl")
    if a.candidates and os.path.abspath(a.candidates) != os.path.abspath(cand):
        import shutil
        shutil.copy(a.candidates, cand)
    scored = os.path.join(a.out, "candidates_scored.jsonl")

    if "sample" in stages:
        if a.adapter == "auto":
            hits = glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
            if not hits:
                raise SystemExit("--adapter auto: no adapter_config.json under /kaggle/input")
            a.adapter = os.path.dirname(hits[0])
        if not a.adapter:
            raise SystemExit("sample needs --adapter (the SFT policy)")
        from llm_track import clean_pool
        pool, _ = clean_pool(a)
        sources = pool[a.offset:len(pool) - HOLDOUT][:a.n_sources]
        log(f"pool {len(pool)}; quality sources pool[{a.offset}:{a.offset + len(sources)}]")
        sample(a, sources, cand)
    if "score" in stages:
        score(a, cand, scored)
    if "select" in stages:
        select(a, scored)


if __name__ == "__main__":
    main()
