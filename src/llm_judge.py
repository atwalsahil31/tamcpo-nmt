"""LLM judge as a second, independent TAM rater (replaces human TAM judgments; no manual annotation).

Why: gen-TAM accuracy is scored by the same Stanza + rule stack that builds the TAM negatives, so the evaluation is
partly circular. An open LLM from a different family (Qwen2.5, not Llama/Stanza) labels the main-clause TAM of
each Hindi output given the English source, blind to which system produced it and to the gold label.

Three steps:
    python llm_judge.py build                 # local: data/judge_items.jsonl (unique src/hyp pairs, all systems)
    python llm_judge.py judge --out outputs   # Kaggle (profile judge, vLLM, 2xT4): judge + HDTB gold check
    python llm_judge.py report --res results_tam-llm-judge/outputs   # local: agreement, judge-based acc, McNemar

Reported: (1) judge accuracy on UD Hindi-HDTB gold (validates the judge itself on human Hindi);
(2) judge vs Stanza-scorer agreement on MT outputs (raw + Cohen's kappa, on label and on correct/incorrect);
(3) gen-TAM accuracy re-computed with judge labels, and exact McNemar PO vs SFT in-domain and OOD.
"""
import argparse
import json
import os
import re
from collections import Counter, defaultdict
from math import comb

LABELS = ["perf", "pres_perf", "past_perf", "prog", "hab_pres", "hab_past", "fut", "imp",
          "copula_pres", "copula_past", "other"]
GOLD_OK = {"perf": {"perf"}, "pres_perf": {"pres_perf"}, "prog": {"prog"}, "fut": {"fut"}, "imp": {"imp"}}

CAP = 1200  # chars per sentence in the prompt (only degenerate/looping outputs are longer)

# Descriptive names for the judge (short codes like perf/past_perf confused it in the smoke run); mapped back to
# the scorer's codes (gen_tam_eval.hyp_tam) for comparison.
NAMES = {"simple_past": "perf", "present_perfect": "pres_perf", "past_perfect": "past_perf",
         "progressive": "prog", "habitual_present": "hab_pres", "habitual_past": "hab_past", "future": "fut",
         "imperative": "imp", "copula_present": "copula_pres", "copula_past": "copula_past", "other": "other"}

PROMPT = """You are an expert in Hindi grammar. Find the verb group of the MAIN clause of the Hindi sentence and classify its tense-aspect-mood.

How to find the main clause:
- Subordinate material is NOT the main clause: anything after कि (reported speech/complement), relative clauses (जो/जिसे/जिससे/जहाँ/जब ... ), conjunctive participles (-कर/-के, e.g. जीतकर), infinitives (-ना/-ने), and participial modifiers (उपयोग की जाने वाली, किए गए).
- In "X ने कहा/बताया/तर्क दिया/सुझाव दिया/संकेत दिया कि ...", the main verb is the reporting verb BEFORE कि.
- If two main clauses are joined by और/लेकिन, use the first one.
- Judge the Hindi as written, even if it is a poor translation.

Labels (verb group = main verb + its auxiliaries):
- simple_past: perfective form with NO है/था auxiliary: गया, किया, खाया, घोषणा की, क्रैश हुआ, हासिल किए, किया गया (passive)
- present_perfect: perfective participle + है/हैं/हूँ/हो: गया है, किया है, की गई हैं
- past_perfect: perfective participle + था/थी/थे/थीं: गया था, किया था
- progressive: verb stem + रहा/रही/रहे (+ है/था): जा रहा है, कर रहे थे
- habitual_present: imperfective -ता/-ती/-ते + है/हैं/हूँ: जाता है, होता है, होती है, करते हैं, जलता रहता है, कर सकता है, किया जाता है
- habitual_past: imperfective -ता/-ती/-ते + था/थी/थे: जाता था, होती थी
- future: -गा/-गी/-गे or होगा: जाएगा, करेंगे, किया जाएगा, कर सकेगा
- imperative: command/request/instruction: जाओ, कीजिए, करें (as instruction), न करें
- copula_present: noun/adjective predicate + है/हैं, or है as the main verb: वह डॉक्टर है, यह संभव है
- copula_past: noun/adjective predicate + था/थी/थे: वह डॉक्टर था
- other: subjunctive (करे/जाए not as instruction), चाहिए, fragments, no finite verb

Note: है/हैं = PRESENT, था/थी/थे = PAST. The tense of an auxiliary chain is decided by its LAST word.

Examples (invented sentences, not from any test set):
"हर साल यहाँ मेला लगता है।" -> {{"verb": "लगता है", "label": "habitual_present"}}
"किसान ने खेत में बीज बोए।" -> {{"verb": "बीज बोए", "label": "simple_past"}}
"मंत्री ने तर्क दिया कि योजना महँगी थी।" -> {{"verb": "तर्क दिया", "label": "simple_past"}}
"पुलिस ने कहा कि वे जाँच कर रहे हैं।" -> {{"verb": "कहा", "label": "simple_past"}}
"टीम ने फ़ाइनल जीतकर ट्रॉफी हासिल की।" -> {{"verb": "हासिल की", "label": "simple_past"}}
"सरकार ने नई नीति लागू की है जिससे लोगों को लाभ होगा।" -> {{"verb": "लागू की है", "label": "present_perfect"}}

English source (context only; do NOT label the English): {src}
Hindi sentence: {hyp}

Answer with JSON only: {{"verb": "<main-clause verb group copied from the Hindi>", "label": "<one label>"}}"""

PROMPT_NO_SRC = PROMPT.replace("English source (context only; do NOT label the English): {src}\n", "")


# ----------------------------------------------------------------------------- build (local)
def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


RUNS = [  # (domain, [(items file, {system: hyp key / tam key suffix})]); NTREX pools into "ood" (1,028 items)
    ("in", [("results_tam-gen-eval/outputs/gen_tam_items.jsonl", {"it2": "it2", "base": "base", "sft": "sft", "ref": "ref"}),
            ("results_eval_po/outputs/gen_po_tam_cpo_s42/gen_tam_items.jsonl", {"po": "po_tam_cpo_s42"})]),
    ("ood", [("results_tam-gen-ood/outputs/gen_tam_items.jsonl", {"it2": "it2", "base": "base", "sft": "sft", "ref": "ref"}),
             ("results_tam-eval-po-ood/outputs/gen_po_tam_cpo_s42_ood/gen_tam_items.jsonl", {"po": "po_tam_cpo_s42_ood"})]),
    ("ood", [("results_tam-gen-ntrex/outputs/gen_tam_items.jsonl", {"it2": "it2", "base": "base", "sft": "sft", "ref": "ref"}),
             ("results_tam-ood-seeds/outputs/gen_po_tam_cpo_s42_ntrex/gen_tam_items.jsonl", {"po": "po_tam_cpo_s42_ntrex"})]),
]


def collect():
    """rows: one per (item, system) with src, gold, set, hyp, scorer tag."""
    rows = []
    for dom, files in RUNS:
        data = [(load(p), m) for p, m in files]
        n = len(data[0][0])
        for i in range(n):
            base = data[0][0][i]
            for recs, m in data:
                r = recs[i]
                assert r["src"] == base["src"]
                for sysname, key in m.items():
                    hyp = r["ref"] if key == "ref" else r[f"hyp_{key}"]
                    rows.append({"dom": dom, "set": r["set"], "i": i, "src": r["src"], "gold": r["gold"],
                                 "system": sysname, "hyp": hyp, "scorer": r[f"tam_{key}"]})
    return rows


def build(a):
    rows = collect()
    uniq = {}
    for r in rows:
        uniq.setdefault((r["src"], r["hyp"]), None)
    if a.skip_done:  # only pairs not judged in an earlier run (judge_items.jsonl of that run)
        done = {(r["src"], r["hyp"]) for r in load(a.skip_done)}
        uniq = {k: None for k in uniq if k not in done}
    items = [{"id": k, "src": s, "hyp": h} for k, (s, h) in enumerate(uniq)]
    # grouped by source (each prompt is judged independently; grouping helps gzip + vLLM prefix caching)
    os.makedirs("data", exist_ok=True)
    with open(a.items, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{len(rows)} (item, system) rows -> {len(items)} unique src/hyp pairs -> {a.items}")


# ----------------------------------------------------------------------------- judge (Kaggle)
def parse_label(text):
    m = re.search(r'"label"\s*:\s*"([a-z_]+)"', text)
    lab = m.group(1) if m else next((l for l in sorted(NAMES, key=len, reverse=True) if l in text), None)
    return NAMES.get(lab, "unparsed")


def judge(a):
    os.makedirs(a.out, exist_ok=True)
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)  # expandable_segments breaks vLLM's memory profiling
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"     # no FlashInfer on T4 (sm75)
    from vllm import LLM, SamplingParams
    # T4: eager mode (CUDA-graph capture OOMs), moderate memory fraction and batch width
    llm = LLM(model=a.model, quantization="awq" if "AWQ" in a.model else None, dtype="half",
              tensor_parallel_size=a.tp, max_model_len=a.max_len, gpu_memory_utilization=0.85,
              max_num_seqs=64, enable_prefix_caching=True, enforce_eager=True, seed=0)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=64)

    def run(prompts):
        chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                 for p in prompts]
        outs = llm.generate(chats, sp)
        return [o.outputs[0].text for o in outs]

    # (1) HDTB gold: Hindi only, no English (validates the judge on human-annotated Hindi)
    if a.no_hdtb:
        keep = []
    from validate_tagger import URL, gold_tam, read_conllu
    import urllib.request
    os.makedirs("cache/hdtb", exist_ok=True)
    path = "cache/hdtb/hi_hdtb-ud-test.conllu"
    if not a.no_hdtb and not os.path.exists(path):
        urllib.request.urlretrieve(URL.format(ref="r2.14", split="test"), path)
    sents = [] if a.no_hdtb else read_conllu(path)
    gold = [gold_tam(s) for s in sents]
    keep = [(s.text, g) for s, g in zip(sents, gold) if g not in ("none",)]
    if a.limit:
        keep = keep[:a.limit]
    raw = run([PROMPT_NO_SRC.format(hyp=t[:CAP]) for t, _ in keep]) if keep else []
    with open(os.path.join(a.out, "judge_hdtb.jsonl"), "w", encoding="utf-8") as f:
        for (t, g), r in zip(keep, raw):
            f.write(json.dumps({"text": t, "gold": g, "judge": parse_label(r), "raw": r}, ensure_ascii=False) + "\n")
    ev = [(g, parse_label(r)) for (_, g), r in zip(keep, raw) if g in GOLD_OK]
    print(f"[judge] HDTB test eval-class acc {sum(g == p for g, p in ev) / max(1, len(ev)):.4f} (n={len(ev)})", flush=True)

    # (2) MT outputs
    items = load(a.items)
    if a.limit:
        items = items[:a.limit]
    raw = run([PROMPT.format(src=it["src"][:CAP], hyp=it["hyp"][:CAP]) for it in items])
    with open(os.path.join(a.out, "judge_items.jsonl"), "w", encoding="utf-8") as f:
        for it, r in zip(items, raw):
            f.write(json.dumps({**it, "judge": parse_label(r), "raw": r}, ensure_ascii=False) + "\n")
    print(f"[judge] {len(items)} MT items; labels {dict(Counter(parse_label(r) for r in raw))}", flush=True)
    json.dump({"model": a.model, "prompt": PROMPT, "n_hdtb": len(keep), "n_items": len(items)},
              open(os.path.join(a.out, "judge_info.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


# ----------------------------------------------------------------------------- report (local)
def kappa(x, y):
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[k] * cy[k] for k in cx) / n ** 2
    return round((po - pe) / (1 - pe), 4) if pe < 1 else 1.0


def mcnemar(a_ok, b_ok):
    b01 = sum(x and not y for x, y in zip(a_ok, b_ok))
    b10 = sum(y and not x for x, y in zip(a_ok, b_ok))
    n = b01 + b10
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(b01, b10) + 1)) / 2 ** n) if n else 1.0
    return b01, b10, round(p, 5)


def report(a):
    res = a.res
    hd = load(os.path.join(res, "judge_hdtb.jsonl"))
    lab = {(r["src"], r["hyp"]): r["judge"] for r in load(os.path.join(res, "judge_items.jsonl"))}
    rows = [r for r in collect() if (r["src"], r["hyp"]) in lab]
    for r in rows:
        r["judge"] = lab[(r["src"], r["hyp"])]
    out = {"model": json.load(open(os.path.join(res, "judge_info.json"), encoding="utf-8"))["model"]}

    # (1) judge on HDTB gold, vs the Stanza scorer on the same sentences (from the tagger-validation run)
    ev = [r for r in hd if r["gold"] in GOLD_OK]
    out["hdtb"] = {"judge_acc_eval_classes": round(sum(r["gold"] == r["judge"] for r in ev) / len(ev), 4), "n": len(ev),
                   "per_class_recall": {g: round(sum(r["judge"] == g for r in ev if r["gold"] == g) /
                                                 max(1, sum(r["gold"] == g for r in ev)), 4) for g in GOLD_OK}}
    tv = os.path.join("results_tam-tagger-val", "outputs", "tagger_validation_items.jsonl")
    if os.path.exists(tv):
        st = {r["text"]: r["pred"] for r in load(tv)}
        both = [r for r in ev if r["text"] in st]
        out["hdtb"]["stanza_acc_same_items"] = round(sum(st[r["text"]] == r["gold"] for r in both) / max(1, len(both)), 4)

    # (2) agreement judge vs scorer on MT outputs (all systems pooled, refs excluded)
    mt = [r for r in rows if r["system"] != "ref"]
    sc = [r["scorer"] if r["scorer"] in LABELS else "other" for r in mt]
    jd = [r["judge"] if r["judge"] in LABELS else "other" for r in mt]
    ok_s = [r["scorer"] in GOLD_OK[r["gold"]] for r in mt]
    ok_j = [r["judge"] in GOLD_OK[r["gold"]] for r in mt]
    out["agreement"] = {"n": len(mt), "label_raw": round(sum(x == y for x, y in zip(sc, jd)) / len(mt), 4),
                        "label_kappa": kappa(sc, jd),
                        "correct_raw": round(sum(x == y for x, y in zip(ok_s, ok_j)) / len(mt), 4),
                        "correct_kappa": kappa(ok_s, ok_j),
                        "unparsed_judge": sum(r["judge"] == "unparsed" for r in mt)}

    # (3) gen-TAM accuracy with judge labels (unparsed = wrong, as in mcnemar_gen) + McNemar vs SFT
    by = defaultdict(dict)
    for r in rows:
        by[(r["dom"], r["system"])][(r["set"], r["i"])] = r
    acc = {}
    for (dom, s), d in sorted(by.items()):
        keys = sorted(d)
        ok_j = [d[k]["judge"] in GOLD_OK[d[k]["gold"]] for k in keys]
        ok_s = [d[k]["scorer"] in GOLD_OK[d[k]["gold"]] for k in keys]
        e = {"n": len(keys), "judge_acc": round(sum(ok_j) / len(keys) * 100, 1),
             "scorer_acc": round(sum(ok_s) / len(keys) * 100, 1)}
        for g in ("prog", "fut", "pres_perf"):
            kk = [k for k in keys if d[k]["gold"] == g]
            if kk:
                e[f"judge_{g}"] = round(sum(d[k]["judge"] in GOLD_OK[g] for k in kk) / len(kk) * 100, 1)
        if s != "sft" and (dom, "sft") in by:
            ref = by[(dom, "sft")]
            e["mcnemar_vs_sft_judge"] = mcnemar([ref[k]["judge"] in GOLD_OK[ref[k]["gold"]] for k in keys], ok_j)
            e["mcnemar_vs_sft_scorer"] = mcnemar([ref[k]["scorer"] in GOLD_OK[ref[k]["gold"]] for k in keys], ok_s)
        acc[f"{dom}:{s}"] = e
    out["gen_tam"] = acc
    json.dump(out, open(os.path.join(res, "judge_report.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "judge", "report"])
    ap.add_argument("--items", default="data/judge_items.jsonl")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--res", default="results_tam-llm-judge/outputs")
    ap.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct-AWQ")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--skip-done", default=None, help="build: leave out src/hyp pairs already in this judged file")
    ap.add_argument("--no-hdtb", type=int, default=0, help="judge: skip the HDTB gold part")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N HDTB sentences and N items")
    a = ap.parse_args()
    {"build": build, "judge": judge, "report": report}[a.mode](a)
