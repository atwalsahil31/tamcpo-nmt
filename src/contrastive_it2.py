"""TAM contrastive accuracy of IndicTrans2-1B (En->Hi) on given pair files (same pairs as the LLM track).

    python contrastive_it2.py --out outputs --pairs data/tam_pairs_flores_dev.jsonl data/tam_pairs_challenge.jsonl
"""
import argparse
import json
import os
from collections import defaultdict

import torch

from pilot import EN2HI, IT2


def score(mt, pairs):
    srcs = [p["src"] for p in pairs]
    pos_s, pos_m = mt.loglik(srcs, [p["pos"] for p in pairs])
    neg_s, neg_m = mt.loglik(srcs, [p["neg"] for p in pairs])
    by = defaultdict(lambda: [0, 0])
    for p, ps, ns, pm, nm in zip(pairs, pos_s, neg_s, pos_m, neg_m):
        p.update(pos_lp=ps, neg_lp=ns, correct=ps > ns, correct_norm=pm > nm)
        for key in ("all", p["rule"]) + (("en_verified",) if p.get("en_ok") else ()):
            by[key][0] += p["correct"]
            by[key][1] += 1
    return {k: {"acc": round(c / n, 4), "n": n} for k, (c, n) in sorted(by.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--pairs", nargs="+", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mt = IT2(EN2HI, "eng_Latn", "hin_Deva", "cuda:0" if torch.cuda.is_available() else "cpu")
    report = {}
    for path in a.pairs:
        with open(path, encoding="utf-8") as f:
            pairs = [json.loads(l) for l in f if l.strip()]
        name = os.path.splitext(os.path.basename(path))[0]
        report[name] = score(mt, pairs)
        print("[it2]", name, json.dumps(report[name]), flush=True)
        with open(os.path.join(a.out, f"{name}_it2_scored.jsonl"), "w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "contrastive_it2.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
