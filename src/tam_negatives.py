"""Step 5 at scale: TAM negatives from BPCC references for preference training + a held-out challenge set.

Sources come from llm_track.clean_pool (same seed as SFT): pool[n_train:-5000] -> training pairs,
pool[-5000:] -> TAM challenge set (Step 10; never trained on). Uses the pilot's rules (tam.py).

    python tam_negatives.py --out outputs --n-sources 40000
"""
import argparse
import json
import logging
import os
import re
import time
from collections import Counter

import torch

from llm_track import clean_pool
from tam import build_pairs

HOLDOUT = 5000


# English progressive: be-form (+ optional adverb) + -ing verb, or "been ...ing"
PROG_EN = re.compile(r"(?:\b(?:am|is|are|was|were|be|been)|'s|'re|'m)\s+(?:\w+ly\s+|not\s+)?\w{2,}ing\b", re.I)


def prog_sources(a):
    """Fresh BPCC sources for extra progressive pairs: subsets not used anywhere else, English side
    prefiltered for a progressive form, deduplicated against the whole seed pool (SFT, preference and
    challenge sources) and against all FLORES / IN22 / NTREX test sentences."""
    import random
    from llm_track import _norm, load_bpcc
    from pilot import ntrex as _ntrex
    seed_pool, _ = clean_pool(a)
    seen = {_norm(x["src"]).lower() for x in seed_pool} | {_norm(x["tgt"]).lower() for x in seed_pool}
    try:
        seen |= {_norm(x).lower() for x in _ntrex()[0] + _ntrex()[1]}
    except Exception as e:  # noqa: BLE001
        print("[tam] NTREX unavailable for dedup:", e, flush=True)
    raw = load_bpcc(a.extra_subsets.split(","))
    held = set()
    from pilot import flores, in22
    for split in ("dev", "devtest"):
        held |= {_norm(x).lower() for x in flores(split, "eng_Latn") + flores(split, "hin_Deva")}
    for name in ("IN22-Gen", "IN22-Conv"):
        d = in22(name)
        if d:
            held |= {_norm(x).lower() for x in d[0] + d[1]}
    out, drop = [], Counter()
    for en, hi in raw:
        en, hi = _norm(en), _norm(hi)
        k = en.lower()
        if not (3 <= len(en.split()) <= 60):
            drop["length"] += 1
        elif k in seen or hi.lower() in seen:
            drop["in_seed_pool"] += 1
        elif k in held or hi.lower() in held:
            drop["test_overlap"] += 1
        elif not PROG_EN.search(en):
            drop["not_prog"] += 1
        else:
            seen.add(k)
            out.append({"src": en, "tgt": hi})
    random.Random(a.seed).shuffle(out)
    print(f"[tam] prog_extra: {len(raw)} raw -> {len(out)} prefiltered (drop {dict(drop)}); "
          f"parsing {min(len(out), a.extra_max)}", flush=True)
    return out[:a.extra_max]


def run(pairs_src, nlp_hi, nlp_en, chunk, tag):
    out, t0 = [], time.time()
    for i in range(0, len(pairs_src), chunk):
        part = pairs_src[i:i + chunk]
        out += build_pairs([x["src"] for x in part], [x["tgt"] for x in part], nlp_hi, nlp_en)
        print(f"[tam {tag}] {i + len(part)}/{len(pairs_src)} sources -> {len(out)} pairs "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    return out


def stats(pairs):
    return {"pairs": len(pairs), "en_verified": sum(p["en_ok"] for p in pairs),
            "by_rule": dict(Counter(p["rule"] for p in pairs)),
            "by_rule_en_verified": dict(Counter(p["rule"] for p in pairs if p["en_ok"]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--n-sources", type=int, default=40000)
    ap.add_argument("--n-train", type=int, default=20000, help="SFT size: these sources are skipped")
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--source", default="bpcc")
    ap.add_argument("--bpcc-subsets", default="bpcc-seed-latest")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sets", default="flores_dev,challenge,train",
                    help="comma list; OOD eval-only sets: flores_devtest,in22_gen,in22_conv,ntrex; "
                         "extra progressive training pairs: prog_extra")
    ap.add_argument("--extra-subsets", default="daily,ilci,massive",
                    help="prog_extra: BPCC subsets to mine (never used elsewhere in the project)")
    ap.add_argument("--extra-max", type=int, default=40000, help="prog_extra: max prefiltered sources to parse")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import spacy
    import stanza
    logging.getLogger("stanza").setLevel(logging.ERROR)
    nlp_hi = stanza.Pipeline("hi", processors="tokenize,pos,lemma,depparse", verbose=False,
                             use_gpu=torch.cuda.is_available())
    nlp_en = spacy.load("en_core_web_sm")

    from pilot import flores, in22, ntrex
    sets = a.sets.split(",")
    srcs = {}
    if {"challenge", "train"} & set(sets):
        pool, _ = clean_pool(a)
        srcs["train"] = pool[a.n_train:len(pool) - HOLDOUT][:a.n_sources]
        srcs["challenge"] = pool[len(pool) - HOLDOUT:]
        print(f"[tam] pool {len(pool)}; training sources {len(srcs['train'])}; "
              f"challenge sources {len(srcs['challenge'])}", flush=True)
    for split in ("dev", "devtest"):
        if f"flores_{split}" in sets:
            srcs[f"flores_{split}"] = [{"src": e, "tgt": h} for e, h in
                                       zip(flores(split, "eng_Latn"), flores(split, "hin_Deva"))]
    for name, key in (("IN22-Gen", "in22_gen"), ("IN22-Conv", "in22_conv")):
        if key in sets:
            d = in22(name)
            if d is None:
                raise SystemExit(f"{name} unavailable")
            srcs[key] = [{"src": e, "tgt": h} for e, h in zip(*d)]
    if "ntrex" in sets:
        srcs["ntrex"] = [{"src": e, "tgt": h} for e, h in zip(*ntrex())]
    if "prog_extra" in sets:
        srcs["prog_extra"] = prog_sources(a)
    report = {}
    for tag in sets:
        src, fn = srcs[tag], f"tam_pairs_{tag}.jsonl"
        pairs = run(src, nlp_hi, nlp_en, a.chunk, tag)
        if tag == "prog_extra":  # only the rare category is wanted from this pool
            pairs = [p for p in pairs if p["rule"] == "prog"]
        with open(os.path.join(a.out, fn), "w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        report[tag] = {"sources": len(src), **stats(pairs)}
        print(f"[tam] {tag}: {json.dumps(report[tag], ensure_ascii=False)}", flush=True)
    with open(os.path.join(a.out, "tam_negatives_stats.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
