"""Revision task B6: rebuild the quality pairs with a different QE model (MetricX-24 hybrid, QE mode) instead of
CometKiwi, reusing the same k=8 SFT candidates (candidates_scored.jsonl from quality_pairs.py), then optionally run
preference training on them.

Selection mirrors quality_pairs.select(): best (lowest MetricX) = chosen, worst = rejected, same script filter.
MetricX is on a different scale (0-25, lower = better), so instead of a fixed margin we keep the N pairs with the
largest margins, N = the number of CometKiwi pairs (3,378), so the two runs differ only in which pairs are chosen.

    python qe_rescore.py --out outputs --cands candidates_scored.jsonl --n-pairs 3378 \
        --train -- --quality outputs/quality_pairs_metricx.jsonl --tam data/tam_pairs_train.jsonl ...
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import torch

MX = "google/metricx-24-hybrid-large-v2p6"


def log(*a):
    print(f"[qe {time.strftime('%H:%M:%S')}]", *a, flush=True)


def metricx_qe(src, hyps, bs=16):
    """MetricX-24 hybrid without a reference (QE mode). Lower = better."""
    from metricx24.models import MT5ForRegression
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("google/mt5-xl")
    model = MT5ForRegression.from_pretrained(MX, torch_dtype=torch.float32).cuda().eval()
    order = sorted(range(len(hyps)), key=lambda i: len(src[i]) + len(hyps[i]))  # length-sorted batches
    out = [None] * len(hyps)
    t0 = time.time()
    with torch.no_grad():
        for k in range(0, len(order), bs):
            ix = order[k:k + bs]
            texts = [f"source: {src[i]} candidate: {hyps[i]}" for i in ix]
            seqs = [x[:-1] for x in tok(texts, max_length=1024, truncation=True)["input_ids"]]  # drop EOS
            L = max(map(len, seqs))
            ids = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x in seqs]).cuda()
            am = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in seqs]).cuda()
            with torch.autocast("cuda", dtype=torch.float16, enabled=False):
                pred = model(input_ids=ids, attention_mask=am).predictions.float().cpu().tolist()
            for i, p in zip(ix, pred):
                out[i] = p
            if k // bs % 200 == 0:
                log(f"metricx {k + len(ix)}/{len(order)} ({(time.time() - t0) / 60:.1f} min)")
    del model
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--cands", default="auto", help="candidates_scored.jsonl ('auto' = search /kaggle/input)")
    ap.add_argument("--n-pairs", type=int, default=3378)
    ap.add_argument("--max-chosen", type=float, default=10.0, help="drop sources whose best candidate is worse")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--train", action="store_true", help="then run pref_train.py with the args after --")
    a, rest = ap.parse_known_args()
    rest = [x for x in rest if x != "--"]
    os.makedirs(a.out, exist_ok=True)
    path = a.cands
    if path == "auto":
        path = sorted(glob.glob("/kaggle/input/**/candidates_scored.jsonl", recursive=True))[0]
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    log(f"{len(rows)} sources from {path}")

    from llm_track import _script_ratio
    uniq = sorted({(r["src"], t) for r in rows for t in r["cands"] if t})
    log(f"{len(uniq)} unique (source, candidate) pairs to score")
    scores = dict(zip(uniq, metricx_qe([s for s, _ in uniq], [t for _, t in uniq], a.bs)))

    cand, drop = [], {"empty": 0, "all_same": 0, "low_chosen": 0}
    for r in rows:
        c = [(scores[(r["src"], t)], t) for t in r["cands"] if t]
        if len({t for _, t in c}) < 2:
            drop["empty" if len(c) < 2 else "all_same"] += 1
            continue
        (sb, best), (sw, worst) = min(c), max(c)  # lower MetricX = better
        if sb > a.max_chosen or _script_ratio(best, 0x900, 0x97F) < 0.8:
            drop["low_chosen"] += 1
            continue
        kiwi = dict(zip(r["cands"], r["kiwi"]))
        cand.append({"src": r["src"], "pos": best, "neg": worst, "mx_pos": sb, "mx_neg": sw,
                     "kiwi_pos": kiwi.get(best), "kiwi_neg": kiwi.get(worst), "ref": r["ref"], "rule": "quality"})
    cand.sort(key=lambda p: p["mx_neg"] - p["mx_pos"], reverse=True)
    pairs = cand[:a.n_pairs]
    margin_min = pairs[-1]["mx_neg"] - pairs[-1]["mx_pos"] if pairs else None
    out = os.path.join(a.out, "quality_pairs_metricx.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # overlap with the CometKiwi pairs: how often do the two QE models pick the same chosen/rejected?
    kp = sorted(glob.glob("/kaggle/input/**/quality_pairs.jsonl", recursive=True)) or ["data/quality_pairs.jsonl"]
    kiwi_pairs = {}
    if os.path.exists(kp[0]):
        kiwi_pairs = {p["src"]: p for p in (json.loads(l) for l in open(kp[0], encoding="utf-8") if l.strip())}
    same_src = [p for p in pairs if p["src"] in kiwi_pairs]
    stats = {"sources": len(rows), "candidates_ok": len(cand), "pairs": len(pairs), "dropped": drop,
             "margin_min_kept": margin_min, "mean_mx_pos": sum(p["mx_pos"] for p in pairs) / max(1, len(pairs)),
             "mean_mx_neg": sum(p["mx_neg"] for p in pairs) / max(1, len(pairs)),
             "overlap_sources_with_kiwi": len(same_src),
             "same_chosen": sum(kiwi_pairs[p["src"]]["pos"] == p["pos"] for p in same_src),
             "same_rejected": sum(kiwi_pairs[p["src"]]["neg"] == p["neg"] for p in same_src),
             "same_pair": sum(kiwi_pairs[p["src"]]["pos"] == p["pos"] and kiwi_pairs[p["src"]]["neg"] == p["neg"]
                              for p in same_src)}
    with open(os.path.join(a.out, "quality_metricx_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    log("stats:", json.dumps(stats))

    if a.train:
        cmd = [sys.executable, "pref_train.py", "--out", a.out, "--quality", out] + rest
        log("running", " ".join(cmd))
        sys.exit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
