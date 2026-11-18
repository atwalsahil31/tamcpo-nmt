"""Step 7 (+ Step 8 ablation losses): preference optimisation of the Llama SFT policy on quality + TAM pairs.

Policy = the SFT LoRA adapter, trained further. Reference = the same adapter frozen at its starting point; its
per-token log-probs are precomputed once, so no second model sits in T4 memory.

Losses (--loss):
  tam_cpo  (ours)  -log sig(beta * (S(y+) - S(y-))) + lam * NLL(y+) + mu * anchor
                   S(y) = sum_diff logp + gamma * sum_shared logp. diff = target tokens between the common token
                   prefix and suffix of y+ and y- (the TAM edit), shared = the rest. anchor = mean over y+ tokens of
                   0.5 * (log pi - log pi_ref)^2, a second-order KL surrogate that keeps the policy near SFT.
  cpo              standard CPO: gamma = 1, mu = 0 (sequence-level; Step 8 system 2)
  ul               NSL-MT-style: lam * NLL(y+) - mean_diff log(1 - p(y-_t))  (Step 8 system 4)

Negatives for the TAM share (--neg): 'tam' (rule-based TAM edits, ours) or 'noise' (Step 8 system 3: the same
positives with random word deletions / swaps / replacements, Bhaskar et al.-style), so 3 vs 5 differs only in y-.

--eval dev,devtest,gen: FLORES dev and/or devtest translation + contrastive accuracy; 'gen' adds generation-based
TAM accuracy (gen_tam_eval.py) on the en-verified --tam-pairs items. --epochs 0 evaluates --adapter as-is.

    python pref_train.py --out outputs --adapter auto --quality data/quality_pairs.jsonl \
        --tam data/tam_pairs_train.jsonl --tam-ratio 0.3 --loss tam_cpo
"""
import argparse
import contextlib
import glob
import json
import math
import os
import random
from collections import Counter
from itertools import zip_longest
import time

import torch
import torch.nn.functional as F

from llm_track import LLAMA, _evaluate, encode_pair, load_model, log, pad_batch


# ---------------------------------------------------------------- data
def find(path):
    """Local path, else the same file name inside an attached Kaggle dataset (kernel source is capped at 1 MB)."""
    if not path or os.path.exists(path):
        return path
    hits = glob.glob(f"/kaggle/input/**/{os.path.basename(path)}", recursive=True)
    if not hits:
        raise SystemExit(f"{path} not found locally or under /kaggle/input")
    return hits[0]


def read(path):
    path = find(path)
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if path else []


def noise(text, vocab, rng, p=0.15):
    """Random-noise negative: each word is deleted, swapped with its right neighbour or replaced by a random
    vocabulary word with probability p (at least one edit)."""
    w = text.split()
    while True:
        out, i = [], 0
        while i < len(w):
            r = rng.random()
            if r < p / 3:
                pass  # delete
            elif r < 2 * p / 3 and i + 1 < len(w):
                out += [w[i + 1], w[i]]
                i += 1
            elif r < p:
                out.append(rng.choice(vocab))
            else:
                out.append(w[i])
            i += 1
        if out and out != w:
            return " ".join(out)


def build_mix(a):
    rng = random.Random(a.seed)
    q = read(a.quality)
    t = [p for p in read(a.tam) if p.get("en_ok") or not a.tam_en_verified_only]
    if a.neg == "noise":
        vocab = sorted({x for p in t for x in p["pos"].split()})
        nrng = random.Random(a.seed + 1)
        t = [{**p, "neg": noise(p["pos"], vocab, nrng), "rule": "noise", "orig_rule": p["rule"]} for p in t]
    rng.shuffle(q)
    rng.shuffle(t)
    if a.tam_balance:  # round-robin over TAM rules, so truncation below keeps rare rules (prog, fut) in full
        by = {}
        for p in t:
            by.setdefault(p["rule"], []).append(p)
        t = [p for grp in zip_longest(*by.values()) for p in grp if p is not None]
    if q and t:  # largest mix with the requested TAM share that the available data allows
        n = min(len(q) / (1 - a.tam_ratio), len(t) / a.tam_ratio) if 0 < a.tam_ratio < 1 else None
        if n is not None:
            q, t = q[:int(round(n * (1 - a.tam_ratio)))], t[:int(round(n * a.tam_ratio))]
        elif a.tam_ratio <= 0:
            t = []
        else:
            q = []
    data = q + t
    if a.max_pairs:
        rng.shuffle(data)
        data = data[:a.max_pairs]
    rng.shuffle(data)
    stats = {"quality": sum(p["rule"] == "quality" for p in data), a.neg: sum(p["rule"] != "quality" for p in data),
             "tam_rules": dict(Counter(p.get("orig_rule", p["rule"]) for p in data if p["rule"] != "quality"))}
    log("mix:", stats)
    return data, stats


def featurize(tok, p, max_len):
    """Encoded y+ and y- plus a per-token 'diff' mask over each target (1 = inside the edited span)."""
    fp, fn = encode_pair(tok, p["src"], p["pos"], max_len), encode_pair(tok, p["src"], p["neg"], max_len)
    tp = [x for x in fp["labels"] if x != -100]
    tn = [x for x in fn["labels"] if x != -100]
    pre = 0
    while pre < min(len(tp), len(tn)) and tp[pre] == tn[pre]:
        pre += 1
    suf = 0
    while suf < min(len(tp), len(tn)) - pre and tp[-1 - suf] == tn[-1 - suf]:
        suf += 1

    def diff_mask(n_tgt):
        m = [0] * pre + [1] * (n_tgt - pre - suf) + [0] * suf
        return m if any(m) else [1] * n_tgt  # identical token strings cannot happen after the audit; be safe

    return {"pos": fp, "neg": fn, "dpos": diff_mask(len(tp)), "dneg": diff_mask(len(tn))}


def token_logps(model, tok, feats):
    """Per-target-token log-probs, list of 1-D tensors (one per sequence)."""
    b = pad_batch(tok, feats)
    b = {k: v.to(model.device) for k, v in b.items()}
    logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1]
    lab = b["labels"][:, 1:]
    lp = torch.gather(F.log_softmax(logits.float(), -1), -1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return [lp[i][lab[i] != -100] for i in range(lp.shape[0])]


# ---------------------------------------------------------------- loss
def pair_loss(a, lp_pos, lp_neg, ref_pos, dpos, dneg):
    dpos, dneg = dpos.to(lp_pos.device).float(), dneg.to(lp_neg.device).float()
    nll = -lp_pos.mean()
    if a.loss == "ul":
        p_neg = lp_neg.exp().clamp(max=1 - 1e-6)
        ul = -(torch.log1p(-p_neg) * dneg).sum() / dneg.sum()
        return a.lam * nll + ul, {"nll": nll.item(), "ul": ul.item()}
    gamma, mu = (1.0, 0.0) if a.loss == "cpo" else (a.gamma, a.mu)
    s_pos = (lp_pos * (dpos + gamma * (1 - dpos))).sum()
    s_neg = (lp_neg * (dneg + gamma * (1 - dneg))).sum()
    margin = s_pos - s_neg
    pref = -F.logsigmoid(a.beta * margin)
    anchor = 0.5 * ((lp_pos - ref_pos.to(lp_pos.device)) ** 2).mean() if mu else lp_pos.new_zeros(())
    return pref + a.lam * nll + mu * anchor, {"pref": pref.item(), "nll": nll.item(), "anchor": anchor.item(),
                                              "margin": margin.item(), "win": float(margin.item() > 0)}


# ---------------------------------------------------------------- train
def train(model, tok, data, a):
    feats = [featurize(tok, p, a.max_len) for p in data]
    model.config.use_cache = False
    ref = None
    if a.loss == "tam_cpo" and a.mu:
        model.eval()
        ref, t0 = [], time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(feats), a.ref_bs):
                ref += [x.cpu() for x in token_logps(model, tok, [f["pos"] for f in feats[i:i + a.ref_bs]])]
        log(f"reference log-probs for {len(ref)} sequences in {(time.time() - t0) / 60:.1f} min")

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    import bitsandbytes as bnb
    opt = bnb.optim.PagedAdamW8bit(params, lr=a.lr, weight_decay=0.0)
    steps = math.ceil(len(feats) * a.epochs / (a.bs * a.grad_accum))
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    scaler = torch.amp.GradScaler("cuda")
    order = []
    rng = random.Random(a.seed)
    for _ in range(math.ceil(a.epochs)):
        idx = list(range(len(feats)))
        rng.shuffle(idx)
        order += idx
    order = order[:steps * a.bs * a.grad_accum]
    t0, hist, agg = time.time(), [], {}
    for step in range(steps):
        for micro in range(a.grad_accum):
            ids = order[(step * a.grad_accum + micro) * a.bs:][:a.bs]
            if not ids:
                continue
            with torch.autocast("cuda", dtype=torch.float16):
                lps = token_logps(model, tok, [feats[i]["pos"] for i in ids] + [feats[i]["neg"] for i in ids])
                loss = 0
                for j, i in enumerate(ids):
                    l, info = pair_loss(a, lps[j], lps[len(ids) + j], ref[i] if ref else None,
                                        torch.tensor(feats[i]["dpos"]), torch.tensor(feats[i]["dneg"]))
                    loss = loss + l / (len(ids) * a.grad_accum)
                    for k, v in info.items():
                        agg.setdefault(k, []).append(v)
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if (step + 1) % a.log_every == 0 or step + 1 == steps:
            row = {"step": step + 1, "lr": sched.get_last_lr()[0], **{k: round(sum(v) / len(v), 4) for k, v in agg.items()}}
            hist.append(row)
            agg = {}
            el = (time.time() - t0) / 60
            log(f"step {step + 1}/{steps} {json.dumps(row)} ({el:.0f} min, eta {el / (step + 1) * (steps - step - 1):.0f})")
    model.save_pretrained(os.path.join(a.out, "adapter_po"))
    tok.save_pretrained(os.path.join(a.out, "adapter_po"))
    info = {"steps": steps, "minutes": round((time.time() - t0) / 60, 1), "n_pairs": len(feats), "log": hist}
    with open(os.path.join(a.out, "po_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    model.config.use_cache = True
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--adapter", default="auto", help="SFT adapter dir or 'auto' (adapter_config.json under /kaggle/input)")
    ap.add_argument("--quality", default=None, help="quality_pairs.jsonl (Step 6)")
    ap.add_argument("--tam", default=None, help="tam_pairs_train.jsonl (Step 5)")
    ap.add_argument("--tam-ratio", type=float, default=0.3)
    ap.add_argument("--tam-en-verified-only", type=int, default=1)
    ap.add_argument("--tam-balance", type=int, default=0, help="1: sample TAM pairs round-robin across rules")
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--loss", choices=["tam_cpo", "cpo", "ul"], default="tam_cpo")
    ap.add_argument("--neg", choices=["tam", "noise"], default="tam")
    ap.add_argument("--tag", default=None, help="name for outputs (default po_<loss>)")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--gamma", type=float, default=0.1, help="weight of shared (non-edited) tokens in S(y)")
    ap.add_argument("--lam", type=float, default=1.0, help="NLL weight")
    ap.add_argument("--mu", type=float, default=1.0, help="anchor weight")
    # LoRA continuation: the doc's 5e-7..1e-6 is for full fine-tuning; LoRA needs roughly 10x more.
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=2, help="pairs per micro-batch (2*bs sequences)")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--ref-bs", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval", default="dev", help="comma list of dev (tuning), devtest, gen; or 'none'")
    ap.add_argument("--tam-pairs", nargs="+", default=["data/tam_pairs_flores_dev.jsonl", "data/tam_pairs_challenge.jsonl"])
    ap.add_argument("--n-test", type=int, default=100000)
    ap.add_argument("--gen-bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default=LLAMA, help="base LLM the adapter belongs to")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    if a.adapter.startswith("auto"):  # 'auto' = the SFT adapter; 'auto:<substr>' = adapter whose path contains it
        want = a.adapter.partition(":")[2] or "sft"
        hits = glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
        hits = [h for h in hits if want in h.lower()] or (hits if want == "sft" else [])
        if not hits:
            raise SystemExit(f"--adapter {a.adapter}: no matching adapter_config.json under /kaggle/input")
        a.adapter = os.path.dirname(sorted(hits)[0])
    log("args:", vars(a))

    tag = a.tag or f"po_{a.loss}"
    if a.epochs > 0:
        data, mix = build_mix(a)
        model, tok = load_model(a.model, a.adapter, trainable=True)
        model = train(model, tok, data, a)
    else:  # evaluation only
        mix = None
        model, tok = load_model(a.model, a.adapter)
        model.eval()
    evals = [] if a.eval == "none" else a.eval.split(",")
    res = {"mix": mix, "args": vars(a)}
    a.contrastive_only = False
    for k, split in enumerate(e for e in evals if e in ("dev", "devtest")):
        a.flores_split = split
        if k:  # contrastive accuracy does not depend on the split: compute it once
            a_tp, a.tam_pairs = a.tam_pairs, []
        r = _evaluate(model, tok, a, f"{tag}_{split}")
        if k:
            a.tam_pairs = a_tp
        res.update(r)
    if "gen" in evals:
        from gen_tam_eval import load_items, tag_and_score
        from llm_track import translate
        items = load_items(a.tam_pairs)
        hyps = translate(model, tok, [it["src"] for it in items], a.gen_bs)
        with open(os.path.join(a.out, f"hyp_{tag}_gen.txt"), "w", encoding="utf-8") as f:
            f.write(chr(10).join(x.replace(chr(10), " ") for x in hyps))
        del model
        torch.cuda.empty_cache()
        rep = tag_and_score(items, {tag: hyps}, os.path.join(a.out, f"gen_{tag}"))
        res["gen_tam"] = {k: rep[tag][k] for k in rep[tag] if k != "confusion"}
        res["gen_tam_confusion"] = rep[tag]["confusion"]
    with open(os.path.join(a.out, f"eval_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()
