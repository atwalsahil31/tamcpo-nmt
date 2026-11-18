"""Revision task B3: out-of-domain gen-TAM with all three TAM-CPO seeds and the enlarged OOD set (+ NTREX-128).

Items are aligned by (set, source). Correct = scorer TAM of the output in GOLD_OK[gold]; unparsed = wrong
(project convention for significance tests). Reports, per system and OOD set, accuracy over parsed outputs
(as in the tables) and over all items; and vs SFT:
  - exact McNemar for each seed,
  - exact McNemar for the per-item majority vote of the three seeds,
  - paired bootstrap over items (10,000 resamples) of mean-over-seeds accuracy minus SFT accuracy. Seeds share
    the test items, so items (not item x seed) are the resampling unit.
Writes OOD_POOLED.md and ood_pooled.json.
"""
import glob
import json
import random
from math import comb

from gen_tam_eval import GOLD_OK

OOD_SETS = ["flores_devtest", "in22_gen", "in22_conv", "ntrex"]
SRC = {  # system -> list of (items file glob, tam key prefix)
    "it2": [("results_tam-gen-ood/outputs/gen_tam_items.jsonl", "tam_it2"),
            ("results_tam-gen-ntrex/outputs/gen_tam_items.jsonl", "tam_it2")],
    "base": [("results_tam-gen-ood/outputs/gen_tam_items.jsonl", "tam_base"),
             ("results_tam-gen-ntrex/outputs/gen_tam_items.jsonl", "tam_base")],
    "sft": [("results_tam-gen-ood/outputs/gen_tam_items.jsonl", "tam_sft"),
            ("results_tam-gen-ntrex/outputs/gen_tam_items.jsonl", "tam_sft")],
    "s42": [("results_tam-eval-po-ood/outputs/gen_*/gen_tam_items.jsonl", "tam_po_tam_cpo_s42"),
            ("results_tam-ood-seeds/outputs/gen_po_tam_cpo_s42_ntrex/gen_tam_items.jsonl", "tam_po_tam_cpo_s42")],
    "s43": [("results_tam-ood-seeds/outputs/gen_po_tam_cpo_s43_ood/gen_tam_items.jsonl", "tam_po_tam_cpo_s43")],
    "s44": [("results_tam-ood-seeds/outputs/gen_po_tam_cpo_s44_ood/gen_tam_items.jsonl", "tam_po_tam_cpo_s44")],
    "seqcpo": [("results_tam-eval-seqcpo/outputs/gen_*/gen_tam_items.jsonl", "tam_po_seq_cpo"),
               ("results_tam-ood-variants/outputs/gen_po_seq_cpo_ntrex/gen_tam_items.jsonl", "tam_po_seq_cpo")],
    "bal": [("results_tam-po-bal/outputs/gen_*/gen_tam_items.jsonl", "tam_po_bal_tam_cpo"),
            ("results_tam-ood-variants/outputs/gen_po_bal_tam_cpo_ntrex/gen_tam_items.jsonl", "tam_po_bal_tam_cpo")],
}
PARSED_BAD = {"none", "multi", "other"}


def load(system):
    out = {}
    for pat, prefix in SRC[system]:
        for f in glob.glob(pat):
            for l in open(f, encoding="utf-8"):
                r = json.loads(l)
                if r["set"] not in OOD_SETS:
                    continue
                key = next((k for k in r if k.startswith(prefix)), None)
                if key:
                    out[(r["set"], r["src"])] = (r["gold"], r[key])
    return out


def mcnemar(a, b):
    b01 = sum(x and not y for x, y in zip(a, b))
    b10 = sum(y and not x for x, y in zip(a, b))
    n = b01 + b10
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(b01, b10) + 1)) / 2 ** n) if n else 1.0
    return b01, b10, p


def main():
    data = {s: load(s) for s in SRC}
    items = sorted(set.intersection(*[set(data[s]) for s in ("sft", "s42", "s43", "s44")]))
    by_set = {st: [k for k in items if k[0] == st] for st in OOD_SETS}
    ok = lambda s, k: data[s][k][1] in GOLD_OK[data[s][k][0]] if k in data[s] else None
    res = {"n_items": len(items), "n_per_set": {st: len(v) for st, v in by_set.items()}, "systems": {}}
    for s in SRC:
        if not all(k in data[s] for k in items):
            res["systems"][s] = {"missing": sum(k not in data[s] for k in items)}
            continue
        row = {}
        for st, ks in list(by_set.items()) + [("pooled", items)]:
            parsed = [k for k in ks if data[s][k][1] not in PARSED_BAD]
            row[st] = {"acc_parsed": round(100 * sum(ok(s, k) for k in parsed) / max(1, len(parsed)), 1),
                       "acc_all": round(100 * sum(ok(s, k) for k in ks) / len(ks), 1)}
        if s != "sft":
            b01, b10, p = mcnemar([ok("sft", k) for k in items], [ok(s, k) for k in items])
            row["mcnemar_vs_sft"] = {"sft_only": b01, "sys_only": b10, "p": round(p, 4)}
        res["systems"][s] = row

    sft = [ok("sft", k) for k in items]
    seeds = [[ok(s, k) for k in items] for s in ("s42", "s43", "s44")]
    maj = [sum(v) >= 2 for v in zip(*seeds)]
    b01, b10, p = mcnemar(sft, maj)
    res["majority_vote"] = {"acc_all": round(100 * sum(maj) / len(items), 1), "sft_only": b01, "maj_only": b10,
                            "p": round(p, 4)}
    mean_seed = [sum(v) / 3 for v in zip(*seeds)]
    diff = [m - s for m, s in zip(mean_seed, sft)]
    obs = sum(diff) / len(diff)
    rng = random.Random(12345)
    n, B = len(diff), 10000
    boots = sorted(sum(diff[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    p_boot = min(1.0, 2 * min(sum(b <= 0 for b in boots), sum(b >= 0 for b in boots)) / B)
    res["seed_mean_bootstrap"] = {"delta_pp": round(100 * obs, 2), "ci95_pp": [round(100 * boots[int(.025 * B)], 2),
                                                                                round(100 * boots[int(.975 * B)], 2)],
                                  "p": round(p_boot, 4)}
    json.dump(res, open("ood_pooled.json", "w"), indent=2)

    L = ["# OOD gen-TAM with 3 TAM-CPO seeds and NTREX-128 (revision task B3)", "",
         f"Items: {len(items)} ({', '.join(f'{k} {v}' for k, v in res['n_per_set'].items())}). "
         "Accuracy over parsed outputs; p = exact McNemar vs SFT on all pooled items (unparsed = wrong).", "",
         "| System | " + " | ".join(OOD_SETS) + " | pooled | p |", "|---" * (len(OOD_SETS) + 3) + "|"]
    for s, row in res["systems"].items():
        if "missing" in row:
            L.append(f"| {s} | (missing {row['missing']} items) |")
            continue
        p = row.get("mcnemar_vs_sft", {})
        L.append(f"| {s} | " + " | ".join(str(row[st]["acc_parsed"]) for st in OOD_SETS) +
                 f" | {row['pooled']['acc_parsed']} | " + (f"{p['p']} ({p['sft_only']} vs {p['sys_only']})" if p else "-") + " |")
    mv, bt = res["majority_vote"], res["seed_mean_bootstrap"]
    L += ["", f"Majority vote of 3 seeds vs SFT: acc_all {mv['acc_all']}, McNemar {mv['sft_only']} vs {mv['maj_only']}, "
              f"p = {mv['p']}.",
          f"Mean over seeds minus SFT (acc_all): {bt['delta_pp']} pp, 95% CI {bt['ci95_pp']}, paired bootstrap p = {bt['p']}."]
    open("OOD_POOLED.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
