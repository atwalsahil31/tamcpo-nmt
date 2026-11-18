"""Single source of truth for every gen-TAM number in the paper (INDIACom revision items 1-3).

Primary metric = ALL-ITEM accuracy (correct / all items; unparsed output = wrong), the same population as the McNemar
tests. Also reported: parse rate and accuracy over parseable outputs (the old table metric).
Populations: in-domain 1,003 (flores_dev 151 + challenge 852), the clean 852-item BPCC challenge subset (FLORES dev
was used for monitoring/tuning), OOD 1,028 (flores_devtest, in22_gen, in22_conv, ntrex). McNemar counts are reported
as (baseline-only correct, system-only correct). Writes FINAL_NUMBERS.json and FINAL_NUMBERS.md.
    python final_numbers.py
"""
import glob
import json
from math import comb

from gen_tam_eval import GOLD_OK

BAD = {"none", "multi", "other"}
CATS = ["perf", "pres_perf", "prog", "fut", "imp"]
POPS = {"in": {"flores_dev", "challenge"}, "clean": {"challenge"},
        "ood": {"flores_devtest", "in22_gen", "in22_conv", "ntrex"}}
G0, OOD0, NT0 = ("results_tam-gen-eval/outputs/gen_tam_items.jsonl", "results_tam-gen-ood/outputs/gen_tam_items.jsonl",
                 "results_tam-gen-ntrex/outputs/gen_tam_items.jsonl")


def gen(d, tag):
    return (glob.glob(f"{d}/outputs/gen_{tag}/gen_tam_items.jsonl") or [None])[0], f"tam_{tag}"


# system -> list of (items file, key); later files only add items not seen yet
LLAMA = {
    "it2": [(G0, "tam_it2"), (OOD0, "tam_it2"), (NT0, "tam_it2")],
    "base": [(G0, "tam_base"), (OOD0, "tam_base"), (NT0, "tam_base")],
    "sft": [(G0, "tam_sft"), (OOD0, "tam_sft"), (NT0, "tam_sft")],
    "s42": [gen("results_eval_po", "po_tam_cpo_s42"),
            ("results_tam-eval-po-ood/outputs/gen_po_tam_cpo_s42_ood/gen_tam_items.jsonl", "tam_po_tam_cpo_s42_ood"),
            ("results_tam-ood-seeds/outputs/gen_po_tam_cpo_s42_ntrex/gen_tam_items.jsonl", "tam_po_tam_cpo_s42")],
    "s43": [gen("results_tam-po-s43", "po_tam_cpo_s43"),
            ("results_tam-ood-seeds/outputs/gen_po_tam_cpo_s43_ood/gen_tam_items.jsonl", "tam_po_tam_cpo_s43")],
    "s44": [gen("results_tam-po-s44", "po_tam_cpo_s44"),
            ("results_tam-ood-seeds/outputs/gen_po_tam_cpo_s44_ood/gen_tam_items.jsonl", "tam_po_tam_cpo_s44")],
    "qcpo": [gen("results_tam-po-qcpo", "po_quality_cpo")],
    "noise": [gen("results_tam-po-noise", "po_noise_tam_cpo")],
    "ul": [gen("results_tam-po-ul", "po_ul")],
    "tamonly": [gen("results_tam-po-tamonly", "po_tamonly_tam_cpo")],
    "seqcpo": [gen("results_tam-eval-seqcpo", "po_seq_cpo"),
               ("results_tam-ood-variants/outputs/gen_po_seq_cpo_ntrex/gen_tam_items.jsonl", "tam_po_seq_cpo")],
    "bal": [gen("results_tam-po-bal", "po_bal_tam_cpo"),
            ("results_tam-ood-variants/outputs/gen_po_bal_tam_cpo_ntrex/gen_tam_items.jsonl", "tam_po_bal_tam_cpo")],
    "bal_prog": [gen("results_tam-po-bal-prog", "po_bal_prog")],
    "mx": [gen("results_tam-qe-metricx", "po_mx_tam_cpo")],
    "rerank": [gen("results_tam-rerank2", "po_tam_cpo_rerank")],
    "sens_gamma03": [gen("results_tam-sens-gamma03", "po_sens_gamma03")],
    "sens_beta03": [gen("results_tam-sens-beta03", "po_sens_beta03")],
    "sens_mu0": [gen("results_tam-sens-mu0", "po_sens_mu0")],
    "sens_g1mu1": [gen("results_tam-sens-g1mu1", "po_sens_g1mu1")],
}
QG = "results_tam-qwen-gen/outputs/gen_tam_items.jsonl"
QWEN = {"qwen_base": [(QG, "tam_base")], "qwen_sft": [(QG, "tam_sft")],
        "qwen_po": [gen("results_tam-qwen-po", "po_qwen_tam_cpo")]}


def load(specs):
    out = {}
    for path, key in specs:
        if not path:
            continue
        try:
            rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        except FileNotFoundError:
            continue
        for r in rows:  # prefix match: OOD runs add suffixes such as _ood / _ntrex to the key
            k = key if key in r else next((x for x in r if x.startswith(key + "_")), None)
            if k:
                out.setdefault((r["set"], r["src"]), (r["gold"], r[k]))
    return out


def stats(d, keys):
    n = len(keys)
    ok = sum(d[k][1] in GOLD_OK[d[k][0]] for k in keys)
    parsed = sum(d[k][1] not in BAD for k in keys)
    e = {"n": n, "correct": ok, "acc_all": round(100 * ok / n, 1) if n else None,
         "parse_rate": round(100 * parsed / n, 1) if n else None,
         "acc_parsed": round(100 * ok / parsed, 1) if parsed else None}
    for c in CATS:
        kk = [k for k in keys if d[k][0] == c]
        if kk:
            e[c] = round(100 * sum(d[k][1] in GOLD_OK[c] for k in kk) / len(kk), 1)
            e[f"n_{c}"] = len(kk)
    return e


def mcnemar(a, b, keys):
    ok = lambda d, k: d[k][1] in GOLD_OK[d[k][0]]
    x = sum(ok(a, k) and not ok(b, k) for k in keys)
    y = sum(not ok(a, k) and ok(b, k) for k in keys)
    n = x + y
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n) if n else 1.0
    return {"base_only": x, "sys_only": y, "p": round(p, 5)}


def table(systems, baseline, extra_ref=None):
    data = {s: load(v) for s, v in systems.items()}
    res = {}
    for s, d in data.items():
        if not d:
            continue
        res[s] = {}
        for pop, sets in POPS.items():
            keys = sorted(k for k in d if k[0] in sets)
            if not keys:
                continue
            e = stats(d, keys)
            for ref in [baseline] + ([extra_ref] if extra_ref else []):
                if s != ref and ref in data:
                    common = [k for k in keys if k in data[ref]]
                    if len(common) == len(keys):
                        e[f"vs_{ref}"] = mcnemar(data[ref], d, keys)
            res[s][pop] = e
    return res


def main():
    out = {"llama": table(LLAMA, "sft", "s42"), "qwen": table(QWEN, "qwen_sft")}
    json.dump(out, open("FINAL_NUMBERS.json", "w"), indent=1)
    md = ["# Final gen-TAM numbers (primary = all-item accuracy; unparsed = wrong)", ""]
    for fam, res in out.items():
        for pop in POPS:
            md += [f"## {fam} / {pop}", "",
                   "| system | n | acc_all | parse% | acc_parsed | perf | pres_perf | prog | fut | vs SFT (base-only/sys-only, p) | vs s42 |",
                   "|---|---|---|---|---|---|---|---|---|---|---|"]
            for s, r in res.items():
                if pop not in r:
                    continue
                e = r[pop]
                f = lambda k: (lambda v: f"{v['base_only']}/{v['sys_only']}, p={v['p']}")(e[k]) if k in e else ""
                md.append(f"| {s} | {e['n']} | {e['acc_all']} | {e['parse_rate']} | {e['acc_parsed']} | {e.get('perf','')} | "
                          f"{e.get('pres_perf','')} | {e.get('prog','')} | {e.get('fut','')} | "
                          f"{f('vs_sft') or f('vs_qwen_sft')} | {f('vs_s42')} |")
            md.append("")
    open("FINAL_NUMBERS.md", "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
