"""Step 10: final metrics on FLORES devtest En->Hi for every system's hypothesis file, with paired bootstrap.

Input: hyp files named hyp_<system>.txt (one line per FLORES devtest sentence) in --hyps (dir or glob; also searched
under /kaggle/input). Metrics: sacreBLEU BLEU / chrF / chrF++, COMET-22 (wmt22-comet-da, reference-based),
CometKiwi (wmt22-cometkiwi-da, used in training/reranking, so reported only for reference) and, with --metricx,
MetricX-24 (a different metric family, to rule out metric gaming), reference-based and, with --metricx-qe, also in
reference-free QE mode (a second QE metric next to CometKiwi). Paired bootstrap (1000 resamples) of every system
against --baseline for chrF++, COMET, CometKiwi and both MetricX modes. Segment scores of every metric are written to
segments.json (used to correlate the metrics with the human 1-5 ratings, human_da_eval.py).

    python metrics.py --out outputs --hyps hyps/ --baseline sft --metricx 1
"""
import argparse
import glob
import json
import os
import random
import time

import torch

from pilot import flores


def log(*a):
    print(f"[m {time.strftime('%H:%M:%S')}]", *a, flush=True)


def corpus(metric, hyps, refs):
    return metric.corpus_score(hyps, [refs]).score


def bootstrap(seg_a, seg_b, n=1000, seed=12345, corpus_fn=None):
    """Two-sided paired bootstrap. seg_* are per-sentence scores (mean-aggregated) unless corpus_fn(idx, which) is
    given (corpus-level metric). Returns delta (b - a), p-value, 95% CI."""
    rng = random.Random(seed)
    m = len(seg_a) if seg_a is not None else corpus_fn.n
    idx_all = list(range(m))
    if corpus_fn is None:
        def agg(ix, s):
            return sum(s[i] for i in ix) / len(ix)
        delta = agg(idx_all, seg_b) - agg(idx_all, seg_a)
        ds = []
        for _ in range(n):
            ix = [rng.randrange(m) for _ in range(m)]
            ds.append(agg(ix, seg_b) - agg(ix, seg_a))
    else:
        delta = corpus_fn(idx_all, "b") - corpus_fn(idx_all, "a")
        ds = []
        for _ in range(n):
            ix = [rng.randrange(m) for _ in range(m)]
            ds.append(corpus_fn(ix, "b") - corpus_fn(ix, "a"))
    ds.sort()
    # p: share of resamples whose delta has the opposite sign (or is 0), two-sided
    p = min(1.0, 2 * min(sum(d <= 0 for d in ds), sum(d >= 0 for d in ds)) / n)
    return {"delta": round(delta, 3), "p": round(p, 4), "ci95": [round(ds[int(.025 * n)], 3), round(ds[int(.975 * n)], 3)]}


def comet_scores(name, data):
    from comet import download_model, load_from_checkpoint
    model = load_from_checkpoint(download_model(name))
    out = model.predict(data, batch_size=64, gpus=1 if torch.cuda.is_available() else 0, progress_bar=False)
    del model
    torch.cuda.empty_cache()
    return out.scores


def metricx_scores(src, hyps, refs, bs=8):
    """MetricX-24 hybrid (lower = better, 0-25). Uses the metricx24 package's MT5ForRegression.
    refs=None -> QE mode (the hybrid model accepts inputs without a reference)."""
    from metricx24.models import MT5ForRegression
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("google/mt5-xl")
    model = MT5ForRegression.from_pretrained("google/metricx-24-hybrid-large-v2p6", torch_dtype=torch.float32).cuda().eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(hyps), bs):
            texts = [f"source: {s} candidate: {h}" + (f" reference: {r}" if r is not None else "") for s, h, r in
                     zip(src[i:i + bs], hyps[i:i + bs], (refs or [None] * len(hyps))[i:i + bs])]
            # metricx24 removes each input's trailing EOS token *before* padding (dropping the last column of a
            # right-padded batch would remove padding, not EOS, from shorter inputs)
            seqs = [x[:-1] for x in tok(texts, max_length=1536, truncation=True)["input_ids"]]
            L = max(map(len, seqs))
            ids = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x in seqs]).cuda()
            am = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in seqs]).cuda()
            out += model(input_ids=ids, attention_mask=am).predictions.float().cpu().tolist()
    del model
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--hyps", default="hyps")
    ap.add_argument("--split", default="devtest")
    ap.add_argument("--baseline", default="sft")
    ap.add_argument("--kiwi", type=int, default=1)
    ap.add_argument("--metricx", type=int, default=1)
    ap.add_argument("--metricx-qe", type=int, default=1)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.hyps, "hyp_*.txt")) if os.path.isdir(a.hyps) else glob.glob(a.hyps))
    if not files:
        files = sorted(glob.glob("/kaggle/input/**/hyp_*.txt", recursive=True))
    src, ref = flores(a.split, "eng_Latn"), flores(a.split, "hin_Deva")
    hyps = {}
    for f in files:
        h = open(f, encoding="utf-8").read().split("\n")
        h = h[:len(ref)] + [""] * (len(ref) - len(h))
        hyps[os.path.basename(f)[4:-4]] = h
    log("systems:", list(hyps))
    from sacrebleu.metrics import BLEU, CHRF
    bleu, chrf, chrfpp = BLEU(), CHRF(), CHRF(word_order=2)
    res = {s: {"bleu": round(corpus(bleu, h, ref), 2), "chrf": round(corpus(chrf, h, ref), 2),
               "chrf++": round(corpus(chrfpp, h, ref), 2)} for s, h in hyps.items()}
    seg = {s: {} for s in hyps}
    names = list(hyps)
    sc = comet_scores("Unbabel/wmt22-comet-da",
                      [{"src": src[i], "mt": hyps[s][i], "ref": ref[i]} for s in names for i in range(len(ref))])
    for k, s in enumerate(names):
        seg[s]["comet"] = sc[k * len(ref):(k + 1) * len(ref)]
        res[s]["comet22"] = round(100 * sum(seg[s]["comet"]) / len(ref), 2)
    log("comet done")
    if a.kiwi:
        sc = comet_scores("Unbabel/wmt22-cometkiwi-da", [{"src": x, "mt": hyps[s][i]} for s in names for i, x in enumerate(src)])
        for k, s in enumerate(names):
            seg[s]["kiwi"] = sc[k * len(ref):(k + 1) * len(ref)]
            res[s]["cometkiwi"] = round(100 * sum(seg[s]["kiwi"]) / len(ref), 2)
        log("kiwi done")
    if a.metricx:
        try:
            for s in names:
                seg[s]["metricx"] = metricx_scores(src, hyps[s], ref)
                res[s]["metricx24"] = round(sum(seg[s]["metricx"]) / len(ref), 3)
            log("metricx done")
        except Exception as e:  # keep the other metrics if MetricX cannot be installed/loaded
            log("metricx failed:", repr(e))
            res["_metricx_error"] = repr(e)
    if a.metricx_qe:
        try:
            for s in names:
                seg[s]["metricx_qe"] = metricx_scores(src, hyps[s], None)
                res[s]["metricx24_qe"] = round(sum(seg[s]["metricx_qe"]) / len(ref), 3)
            log("metricx qe done")
        except Exception as e:
            log("metricx qe failed:", repr(e))
            res["_metricx_qe_error"] = repr(e)
    with open(os.path.join(a.out, "segments.json"), "w", encoding="utf-8") as f:
        json.dump({"src": src, "ref": ref, "hyps": hyps, "scores": seg}, f, ensure_ascii=False)
    with open(os.path.join(a.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    if a.baseline in hyps:
        sig = {}
        for s in names:
            if s == a.baseline:
                continue
            # chrF++ is corpus-level: resample per-sentence sufficient statistics (as sacreBLEU's own paired-bs does)
            st = {w: chrfpp._extract_corpus_statistics(h, [ref]) for w, h in (("a", hyps[a.baseline]), ("b", hyps[s]))}

            class C:
                n = len(ref)

                def __call__(self, ix, which):
                    tot = [sum(col) for col in zip(*(st[which][i] for i in ix))]
                    return chrfpp._compute_score_from_stats(tot).score
            sig[s] = {"chrf++": bootstrap(None, None, a.n_boot, corpus_fn=C()),
                      "comet22": bootstrap([100 * x for x in seg[a.baseline]["comet"]], [100 * x for x in seg[s]["comet"]], a.n_boot)}
            if "kiwi" in seg[s]:
                sig[s]["cometkiwi"] = bootstrap([100 * x for x in seg[a.baseline]["kiwi"]], [100 * x for x in seg[s]["kiwi"]], a.n_boot)
            for m, name in (("metricx", "metricx24"), ("metricx_qe", "metricx24_qe")):
                if m in seg[s] and m in seg[a.baseline]:
                    sig[s][name] = bootstrap(seg[a.baseline][m], seg[s][m], a.n_boot)
            log(s, json.dumps(sig[s]))
        res["_bootstrap_vs_" + a.baseline] = sig
    with open(os.path.join(a.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    log(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
