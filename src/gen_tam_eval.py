"""Generation-based TAM accuracy: does the system *produce* the gold TAM when translating freely?

Test items: English-verified TAM pairs (English main-verb TAM and Hindi reference TAM agree), so the gold label
is trustworthy. Each system translates the English source; Stanza parses the output; the main-clause verb group
is classified at a finer grain than tam.classify (habituals, past perfect, copula ...) and compared to gold.

    python gen_tam_eval.py --out outputs --pairs data/tam_pairs_flores_dev.jsonl data/tam_pairs_challenge.jsonl \
        --systems it2,base,sft --adapter auto
"""
import argparse
import glob
import json
import os
import re
from collections import Counter, defaultdict

import torch

from tam import COPULA, FUT, HO_FUT, PAST, PRES, PROG, _feats, spaced

GOLD_OK = {"perf": {"perf"}, "pres_perf": {"pres_perf"}, "prog": {"prog"}, "fut": {"fut"}, "imp": {"imp"}}


def hyp_tam(sent):
    """Fine-grained TAM of the main clause: prog, perf, pres_perf, past_perf, hab_pres, hab_past, fut, imp,
    copula_pres, copula_past, other, none."""
    root = next((w for w in sent.words if w.deprel == "root"), None)
    if root is None:
        return "none"
    if root.text in COPULA or (root.lemma or "") in ("था", "है"):
        return "copula_past" if root.text in PAST else "copula_pres"
    if root.upos not in ("VERB", "AUX"):
        # nominal predicate: look for a copula depending on the root
        cop = [w.text for w in sent.words if w.head == root.id and w.deprel in ("cop", "aux")]
        if any(c in PAST for c in cop):
            return "copula_past"
        if any(c in PRES for c in cop):
            return "copula_pres"
        return "other"
    auxs = []
    for w in sent.words[root.id:]:
        if w.head == root.id and (w.upos == "AUX" or w.deprel in ("compound", "aux", "aux:pass")):
            auxs.append(w.text)
        else:
            break
    if any(a in PROG for a in auxs):
        return "prog"
    if _feats(root).get("Mood") == "Imp" or (not auxs and root.text.endswith(("ओ", "िए", "इए", "िये", "इये"))):
        return "imp"
    if (not auxs and (root.text in HO_FUT or any(root.text.endswith(s) for s, _, _ in FUT))) or \
            any(a in HO_FUT or any(a.endswith(s) for s, _, _ in FUT) for a in auxs[-1:]):
        return "fut"
    group = [root.text] + auxs
    tense = group[-1] if group[-1] in PRES | PAST else None
    if tense and len(group) < 2:  # bare हो as root (in PRES, excluded from COPULA): no participle to classify
        return "other"
    part = group[-2] if tense else group[-1]
    if re.search(r"(ता|ती|ते|तीं)$", part):
        return "hab_past" if tense in PAST else "hab_pres" if tense in PRES else "other"
    if re.search(r"(ा|ी|े|ीं|ए|ई|या|यी|ये)$", part) and not re.search(r"(ना|नी|ने)$", part):
        return "past_perf" if tense in PAST else "pres_perf" if tense in PRES else "perf"
    return "other"


def load_items(paths):
    items = []
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0].replace("tam_pairs_", "")
        for line in open(path, encoding="utf-8"):
            if line.strip():
                p = json.loads(line)
                if p.get("en_ok"):
                    items.append({"set": name, "src": p["src"], "ref": p["pos"], "gold": p["rule"]})
    return items


def translate_all(items, systems, a):
    srcs = [it["src"] for it in items]
    hyps = {}
    if "it2" in systems:
        from pilot import EN2HI, IT2
        mt = IT2(EN2HI, "eng_Latn", "hin_Deva", "cuda:0")
        hyps["it2"] = mt.translate(srcs)
        del mt
        torch.cuda.empty_cache()
    llm = [s for s in systems if s in ("base", "sft")]
    if llm:
        import contextlib
        from llm_track import LLAMA, load_model, translate
        adapter = a.adapter
        if adapter == "auto":
            hits = sorted(glob.glob("/kaggle/input/**/adapter_config.json", recursive=True))
            hits = [h for h in hits if (a.adapter_match or "") in h.lower()]
            adapter = os.path.dirname(hits[0]) if hits else None
        if "sft" in llm and not adapter:
            raise SystemExit("sft needs --adapter")
        model, tok = load_model(a.model or LLAMA, adapter if "sft" in llm else None)
        for s in llm:
            ctx = model.disable_adapter() if s == "base" and hasattr(model, "disable_adapter") else contextlib.nullcontext()
            with ctx:
                hyps[s] = translate(model, tok, srcs, a.gen_bs)
            print("[gen] translated", s, flush=True)
    return hyps


def tag_and_score(items, hyps, out):
    """Stanza-tag references and hypotheses ({system: [hyp]}), score against gold, write report + items to out."""
    os.makedirs(out, exist_ok=True)
    systems = list(hyps)
    import logging
    import stanza
    logging.getLogger("stanza").setLevel(logging.ERROR)
    nlp = stanza.Pipeline("hi", processors="tokenize,pos,lemma,depparse", verbose=False,
                          use_gpu=torch.cuda.is_available())

    def tams(texts):
        docs = nlp.bulk_process([spaced(t) for t in texts])
        return [hyp_tam(d.sentences[0]) if len(d.sentences) == 1 else "multi" for d in docs]

    report = {}
    tagged = {"ref": tams([i["ref"] for i in items])}
    for s in systems:
        tagged[s] = tams(hyps[s])
    for s, tl in tagged.items():
        by = defaultdict(Counter)
        for it, t in zip(items, tl):
            ok = "match" if t in GOLD_OK[it["gold"]] else ("unparsed" if t in ("multi", "none", "other") else "mismatch")
            for key in ("all", it["gold"], f"set:{it['set']}"):
                by[key][ok] += 1
        report[s] = {k: {**dict(c), "n": sum(c.values()),
                         "acc": round(c["match"] / sum(c.values()), 4),
                         "acc_parsed": round(c["match"] / max(1, c["match"] + c["mismatch"]), 4)}
                     for k, c in sorted(by.items())}
        report[s]["confusion"] = {g: dict(Counter(t for it, t in zip(items, tl) if it["gold"] == g))
                                  for g in GOLD_OK}
        print(f"[gen] {s}:", json.dumps(report[s]["all"]), flush=True)

    rows = []
    for k, it in enumerate(items):
        rows.append({**it, **{f"tam_{s}": tagged[s][k] for s in tagged}, **{f"hyp_{s}": hyps[s][k] for s in systems}})
    with open(os.path.join(out, "gen_tam_items.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "gen_tam_eval.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--systems", default="it2,base,sft")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--adapter-match", default=None, help="with --adapter auto: substring of the adapter path")
    ap.add_argument("--model", default=None, help="base LLM for base/sft (default Llama-3.1-8B-Instruct)")
    ap.add_argument("--gen-bs", type=int, default=16)
    ap.add_argument("--hyps-dir", default=None, help="reuse hyp_<system>.txt files instead of translating")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    items = load_items(a.pairs)
    systems = a.systems.split(",")
    print(f"[gen] {len(items)} en-verified items; gold {dict(Counter(i['gold'] for i in items))}", flush=True)

    if a.hyps_dir:
        hyps = {s: open(os.path.join(a.hyps_dir, f"hyp_{s}.txt"), encoding="utf-8").read().split("\n")[:len(items)]
                for s in systems}
    else:
        hyps = translate_all(items, systems, a)
        for s, h in hyps.items():
            with open(os.path.join(a.out, f"hyp_{s}.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(x.replace("\n", " ") for x in h))

    tag_and_score(items, hyps, a.out)

if __name__ == "__main__":
    main()
