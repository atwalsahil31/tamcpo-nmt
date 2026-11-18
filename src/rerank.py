"""Step 9: QE-reranked decoding. The policy samples k candidates per FLORES source (plus its greedy output),
CometKiwi scores them and the best is kept. Reported separately from the greedy result so the training gain and the
decoding gain stay apart. Optionally also reranks the generation-TAM test items (--gen-tam-pairs) and scores them.

    python rerank.py --out outputs --adapter auto:tam-po-adapter --split devtest --k 8
"""
import argparse
import glob
import json
import os
import shutil
import time

import torch

from quality_pairs import sample


def log(*a):
    print(f"[rr {time.strftime('%H:%M:%S')}]", *a, flush=True)


def resolve(adapter):
    if not adapter.startswith("auto"):
        return adapter
    want = adapter.partition(":")[2] or "sft"
    hits = sorted(h for h in glob.glob("/kaggle/input/**/adapter_config.json", recursive=True) if want in h.lower())
    if not hits:
        raise SystemExit(f"--adapter {adapter}: not found under /kaggle/input")
    return os.path.dirname(hits[0])


def rerank(a, name, srcs, refs, greedy):
    cand = os.path.join(a.out, f"candidates_{name}.jsonl")
    prev = glob.glob(f"/kaggle/input/**/candidates_{name}.jsonl", recursive=True)
    if prev and not os.path.exists(cand):  # reuse candidates from an earlier run (sample() resumes from them)
        shutil.copy(prev[0], cand)
        log("reusing candidates from", prev[0])
    sample(a, [{"src": s, "tgt": r} for s, r in zip(srcs, refs)], cand)
    rows = {json.loads(l)["src"]: json.loads(l) for l in open(cand, encoding="utf-8") if l.strip()}
    from comet import download_model, load_from_checkpoint
    kiwi = load_from_checkpoint(download_model("Unbabel/wmt22-cometkiwi-da"))
    allc = []
    for s, g in zip(srcs, greedy or [None] * len(srcs)):
        cs = [g] + [c for c in rows[s]["cands"] if c] if g is not None else [c for c in rows[s]["cands"] if c]
        allc.append(list(dict.fromkeys(cs)) or [""])
    flat = [{"src": s, "mt": c} for s, cs in zip(srcs, allc) for c in cs]
    sc = kiwi.predict(flat, batch_size=64, gpus=1, progress_bar=False).scores
    del kiwi
    torch.cuda.empty_cache()
    best, k, picked_greedy = [], 0, 0
    for cs in allc:
        s = sc[k:k + len(cs)]
        j = max(range(len(cs)), key=s.__getitem__)
        best.append(cs[j])
        picked_greedy += (j == 0 and greedy is not None)
        k += len(cs)
    with open(os.path.join(a.out, f"hyp_{a.tag}_{name}.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(best) + "\n")
    log(f"{name}: kept greedy for {picked_greedy}/{len(best)}")
    return best, picked_greedy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--adapter", default="auto:tam-po-adapter")
    ap.add_argument("--tag", default="po_tam_cpo_rerank")
    ap.add_argument("--split", default="devtest")
    ap.add_argument("--greedy", default=None, help="greedy hyp file to include as a candidate (glob ok)")
    ap.add_argument("--gen-tam-pairs", nargs="*", default=["data/tam_pairs_flores_dev.jsonl", "data/tam_pairs_challenge.jsonl"])
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-minutes", type=float, default=400)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    a.adapter = resolve(a.adapter)
    log("args:", vars(a))
    from pilot import flores, scores
    en, hi = flores(a.split, "eng_Latn"), flores(a.split, "hin_Deva")
    greedy = None
    if a.greedy:
        hits = glob.glob(a.greedy, recursive=True) or glob.glob(f"/kaggle/input/**/{os.path.basename(a.greedy)}", recursive=True)
        if hits:
            greedy = open(hits[0], encoding="utf-8").read().split("\n")[:len(en)]
            log("greedy candidates from", hits[0])
    res = {"args": vars(a)}
    best, pg = rerank(a, f"flores_{a.split}_en-hi", en, hi, greedy)
    res[f"flores_{a.split}/en-hi"] = {**scores(best, hi), "kept_greedy": pg}
    log(json.dumps(res[f"flores_{a.split}/en-hi"]))
    if a.gen_tam_pairs:
        from gen_tam_eval import load_items, tag_and_score
        items = load_items(a.gen_tam_pairs)
        bt, _ = rerank(a, "gen", [i["src"] for i in items], [i["ref"] for i in items], None)
        rep = tag_and_score(items, {a.tag: bt}, os.path.join(a.out, f"gen_{a.tag}"))
        res["gen_tam"] = {k: v for k, v in rep[a.tag].items() if k != "confusion"}
    with open(os.path.join(a.out, f"eval_{a.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
