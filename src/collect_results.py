"""Collect every system's results into RESULTS.md / results_table.json (Step 8 table).

Per system: FLORES devtest En->Hi BLEU / chrF / chrF++ (recomputed from hyp files, paired bootstrap vs SFT),
contrastive TAM accuracy on the challenge set (all pairs and en-verified), generation-based TAM accuracy
(acc of parsed outputs; overall + prog / fut / pres_perf) with exact McNemar vs SFT, and COMET/MetricX if
results_tam-metrics/outputs/metrics.json exists.

    python collect_results.py
"""
import glob
import json
import os
import statistics
import sys  # noqa: F401

from sacrebleu.metrics import BLEU, CHRF

from gen_tam_eval import GOLD_OK  # noqa: E402
from mcnemar_gen import main as mcnemar  # noqa: E402
from metrics import bootstrap  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
REF = open("cache/flores200_dataset/devtest/hin_Deva.devtest", encoding="utf-8").read().split("\n")[:1012]
GEN0 = "results_tam-gen-eval/outputs/gen_tam_items.jsonl"
IN_DOMAIN = {"flores_dev", "challenge"}  # main gen-TAM table; OOD sets reported separately
OOD = ["flores_devtest", "in22_gen", "in22_conv"]
OOD0 = "results_tam-gen-ood/outputs/gen_tam_items.jsonl"
OOD_ITEMS = {"it2": f"{OOD0}:tam_it2", "base": f"{OOD0}:tam_base", "sft": f"{OOD0}:tam_sft",
             "po_tam_cpo_s42": "results_tam-eval-po-ood/outputs/gen_po_tam_cpo_s42_ood/gen_tam_items.jsonl:tam_po_tam_cpo_s42_ood",
             "po_seq_cpo": "results_tam-eval-seqcpo/outputs/gen_po_seq_cpo/gen_tam_items.jsonl:tam_po_seq_cpo",
             "po_bal_tam_cpo": "results_tam-po-bal/outputs/gen_po_bal_tam_cpo/gen_tam_items.jsonl:tam_po_bal_tam_cpo"}
# system -> hyp_<key>.txt name in the tam-hyps dataset (metrics.json keys)
METRIC_KEY = {"it2": "it2", "base": "base", "sft": "sft", "po_quality_cpo": "po_quality_cpo", "po_noise_tam_cpo": "po_noise",
              "po_ul": "po_ul", "po_tamonly_tam_cpo": "po_tamonly", "po_seq_cpo": "po_seq_cpo", "po_bal_tam_cpo": "po_bal",
              "po_tam_cpo_s42": "po_tam_cpo_s42", "po_tam_cpo_s43": "po_tam_cpo_s43", "po_tam_cpo_s44": "po_tam_cpo_s44",
              "po_tam_cpo_rerank": "po_tam_cpo_rerank"}

# name: (step-8 label, devtest hyp, contrastive json + keys, gen items file:key)
SYSTEMS = {
    "it2": ("1. IndicTrans2-1B (baseline)", "results_pilot_v2/outputs/hyp_flores_devtest_en-hi.txt",
            ("results_it2_contrastive_final/outputs/contrastive_it2.json", "tam_pairs_challenge"), f"{GEN0}:tam_it2"),
    "base": ("Llama-3.1-8B zero-shot", "results_llm/outputs/hyp_base_flores_devtest_en-hi.txt",
             ("results_llm_contrastive_final/outputs/contrastive_base.json", "contrastive_tam_pairs_challenge"), f"{GEN0}:tam_base"),
    "sft": ("Llama SFT (20k BPCC)", "results_llm_sft/outputs/hyp_sft_flores_devtest_en-hi.txt",
            ("results_llm_contrastive_final/outputs/contrastive_sft.json", "contrastive_tam_pairs_challenge"), f"{GEN0}:tam_sft"),
}
PO = [  # tag, label, results dir
    ("po_quality_cpo", "2. SFT + quality pairs, CPO", "results_tam-po-qcpo"),
    ("po_noise_tam_cpo", "3. + random-noise negatives (our loss)", "results_tam-po-noise"),
    ("po_ul", "4. + TAM negatives, unlikelihood (NSL-MT)", "results_tam-po-ul"),
    ("po_tamonly_tam_cpo", "5. TAM negatives only, our loss", "results_tam-po-tamonly"),
    ("po_seq_cpo", "6a. quality + TAM, sequence-level CPO", "results_tam-eval-seqcpo"),
    ("po_bal_tam_cpo", "6b. quality + TAM, our loss, rule-balanced TAM pairs", "results_tam-po-bal"),
    ("po_tam_cpo_s42", "6. quality + TAM, our loss (seed 42)", "results_eval_po"),
    ("po_tam_cpo_s43", "6. quality + TAM, our loss (seed 43)", "results_tam-po-s43"),
    ("po_tam_cpo_s44", "6. quality + TAM, our loss (seed 44)", "results_tam-po-s44"),
    ("po_tam_cpo_rerank", "7. system 6 + CometKiwi reranking (k=8)", "results_tam-rerank2"),
]
for tag, label, d in PO:
    hyp = (glob.glob(f"{d}/outputs/hyp_{tag}*devtest*en-hi.txt") or [None])[0]
    ev = f"{d}/outputs/eval_{tag}.json"
    gen = f"{d}/outputs/gen_{tag}/gen_tam_items.jsonl"
    SYSTEMS[tag] = (label, hyp, (ev, "contrastive_tam_pairs_challenge"), f"{gen}:tam_{tag}")


def lines(p):
    h = open(p, encoding="utf-8").read().split("\n")[:len(REF)]
    return h + [""] * (len(REF) - len(h))


def gen_acc(spec, sets=IN_DOMAIN, groups=("all", "prog", "fut", "pres_perf")):
    path, key = spec.rsplit(":", 1)
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r["set"] in sets]
    out = {"n": len(rows)}
    for g in groups:
        rs = [r for r in rows if g == "all" or r["gold"] == g]
        m = sum(r[key] in GOLD_OK[r["gold"]] for r in rs)
        mm = sum(r[key] not in GOLD_OK[r["gold"]] and r[key] not in ("multi", "none", "other") for r in rs)
        out[g] = round(100 * m / max(1, m + mm), 1)
    return out


def main():
    chrf, chrfpp, bleu = CHRF(), CHRF(word_order=2), BLEU()
    metrics = {}
    if os.path.exists("results_tam-metrics/outputs/metrics.json"):
        metrics = json.load(open("results_tam-metrics/outputs/metrics.json"))
    sft_h = lines(SYSTEMS["sft"][1])
    st_sft = chrfpp._extract_corpus_statistics(sft_h, [REF])
    table = {}
    for name, (label, hyp, (cj, ck), gen) in SYSTEMS.items():
        row = {"label": label}
        if hyp and os.path.exists(hyp):
            h = lines(hyp)
            row.update(bleu=round(bleu.corpus_score(h, [REF]).score, 2), chrf=round(chrf.corpus_score(h, [REF]).score, 2),
                       chrfpp=round(chrfpp.corpus_score(h, [REF]).score, 2))
            if name != "sft":
                st = {"a": st_sft, "b": chrfpp._extract_corpus_statistics(h, [REF])}

                class C:
                    n = len(REF)

                    def __call__(self, ix, w):
                        return chrfpp._compute_score_from_stats([sum(c) for c in zip(*(st[w][i] for i in ix))]).score
                row["chrfpp_vs_sft"] = bootstrap(None, None, 1000, corpus_fn=C())
        if os.path.exists(cj):
            c = json.load(open(cj)).get(ck)
            if c:
                row["contrastive_challenge_env"] = round(100 * (c["en_verified"]["acc"] if "en_verified" in c else c["acc"]), 1)
                if "all" in c:
                    row["contrastive_challenge_all"] = round(100 * c["all"]["acc"], 1)
        if os.path.exists(gen.rsplit(":", 1)[0]):
            row["gen_tam"] = gen_acc(gen)
            if name != "sft":
                row["gen_mcnemar_vs_sft"] = mcnemar(SYSTEMS["sft"][3], gen, IN_DOMAIN)
        if name in OOD_ITEMS and os.path.exists(OOD_ITEMS[name].rsplit(":", 1)[0]):
            spec = OOD_ITEMS[name]
            row["ood_gen_tam"] = {st: gen_acc(spec, {st}, ("all",))["all"] for st in OOD}
            row["ood_gen_tam"].update(gen_acc(spec, set(OOD), ("all", "prog", "fut")))
            if name != "sft":
                row["ood_mcnemar_vs_sft"] = mcnemar(OOD_ITEMS["sft"], spec, set(OOD))
        if METRIC_KEY.get(name) in metrics:
            row["metrics"] = metrics[METRIC_KEY[name]]
            sig = metrics.get("_bootstrap_vs_sft", {}).get(METRIC_KEY[name])
            if sig:
                row["metrics_sig"] = sig
        if len(row) > 1:
            table[name] = row
    seeds = [table[k] for k in ("po_tam_cpo_s42", "po_tam_cpo_s43", "po_tam_cpo_s44") if k in table and "chrf" in table[k]]
    if len(seeds) > 1:
        table["_seeds_tam_cpo"] = {f: [round(statistics.mean(x[f] for x in seeds), 2), round(statistics.stdev(x[f] for x in seeds), 2)]
                                   for f in ("chrf", "chrfpp")}
        table["_seeds_tam_cpo"]["gen_tam_all"] = [round(statistics.mean(x["gen_tam"]["all"] for x in seeds), 2),
                                                 round(statistics.stdev(x["gen_tam"]["all"] for x in seeds), 2)]
        table["_seeds_tam_cpo"]["n"] = len(seeds)
    json.dump(table, open("results_table.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    md = ["# Results: FLORES-200 devtest En→Hi + TAM evaluation", "",
          "chrF/chrF++/BLEU: sacreBLEU defaults (Bhaskar et al. target: chrF 51.21). Δ = paired bootstrap vs SFT "
          "(1000 resamples). Contrastive = challenge set (held-out BPCC), en-verified pairs. Gen-TAM = accuracy of the "
          "produced main-clause TAM on 1003 en-verified items (parsed outputs); p = exact McNemar vs SFT.", "",
          "| System | chrF | chrF++ | Δ chrF++ (p) | BLEU | COMET-22 | MetricX-24 ↓ | Contrastive | Gen-TAM all | prog | fut | pres_perf | Gen p |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in table.items():
        if name.startswith("_"):
            continue
        g, m = r.get("gen_tam", {}), r.get("metrics", {})
        d = r.get("chrfpp_vs_sft")
        mc = r.get("gen_mcnemar_vs_sft")
        md.append("| " + " | ".join(str(x) for x in [
            r["label"], r.get("chrf", "–"), r.get("chrfpp", "–"),
            f"{d['delta']:+.2f} ({d['p']})" if d else "–", r.get("bleu", "–"),
            m.get("comet22", "–"), m.get("metricx24", "–"), r.get("contrastive_challenge_env", "–"),
            g.get("all", "–"), g.get("prog", "–"), g.get("fut", "–"), g.get("pres_perf", "–"),
            mc["p_exact"] if mc else "–"]) + " |")
    if "_seeds_tam_cpo" in table:
        s = table["_seeds_tam_cpo"]
        md += ["", f"System 6 over {s['n']} seeds (mean ± sd): chrF {s['chrf'][0]} ± {s['chrf'][1]}, "
                   f"chrF++ {s['chrfpp'][0]} ± {s['chrfpp'][1]}, Gen-TAM {s['gen_tam_all'][0]} ± {s['gen_tam_all'][1]}"]
    md += ["", "## Out-of-domain generation TAM accuracy (eval-only sets, never used for training or tuning)", "",
           "Items: en-verified TAM pairs built from FLORES devtest, IN22-Gen, IN22-Conv (data/tam_pairs_*.jsonl); "
           "acc of parsed outputs; p = exact McNemar vs SFT on the pooled OOD items.", "",
           "| System | FLORES devtest | IN22-Gen | IN22-Conv | OOD pooled | prog | fut | p |", "|---|---|---|---|---|---|---|---|"]
    for name, r in table.items():
        o = r.get("ood_gen_tam") if not name.startswith("_") else None
        if o:
            mc = r.get("ood_mcnemar_vs_sft")
            md.append(f"| {r['label']} | {o['flores_devtest']} | {o['in22_gen']} | {o['in22_conv']} | {o['all']} (n={o['n']}) "
                      f"| {o['prog']} | {o['fut']} | {mc['p_exact'] if mc else '–'} |")
    if os.path.exists("TAGGER_VALIDATION.md"):
        md += ["", "## Scorer validation", "", "Gen-TAM scorer vs UD Hindi-HDTB gold: 94.2% agreement on the held-out "
               "test split (see TAGGER_VALIDATION.md)."]
    if metrics.get("_metricx_error"):
        md += ["", f"MetricX-24 failed: {metrics['_metricx_error']}"]
    open("RESULTS.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
