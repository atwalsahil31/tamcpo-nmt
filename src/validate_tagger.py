"""Validate the generation-TAM scorer (Stanza parse + gen_tam_eval.hyp_tam rules) against human gold annotation.

Gold: UD Hindi-HDTB (linguist-annotated trees + morphological features). The gold TAM label of each sentence is
derived from the treebank's own *features* (Aspect / Tense / Mood / VerbForm on the root and its auxiliaries), not
from our surface-form rules, so the comparison is independent of tam.py. Two conditions:
  rules_on_gold   hyp_tam applied to the gold tree        -> error of our rules alone
  stanza_pipeline hyp_tam applied to Stanza's parse of the raw sentence text -> error of the scorer as used in eval

    python validate_tagger.py --out outputs                 # downloads HDTB dev+test from GitHub
    python validate_tagger.py --out outputs --no-stanza     # rules_on_gold only (no Stanza needed)
"""
import argparse
import json
import os
import urllib.request
from collections import Counter, defaultdict

URL = "https://raw.githubusercontent.com/UniversalDependencies/UD_Hindi-HDTB/{ref}/hi_hdtb-ud-{split}.conllu"
EVAL_CLASSES = ["perf", "pres_perf", "prog", "fut", "imp"]  # the gold classes gen-TAM accuracy is reported on


class W:  # minimal stand-in for a stanza Word
    def __init__(self, f):
        self.id, self.text, self.lemma, self.upos = int(f[0]), f[1], f[2], f[3]
        self.feats = None if f[5] == "_" else f[5]
        self.head, self.deprel = int(f[6]), f[7]


class S:
    def __init__(self, words, text):
        self.words, self.text = words, text


def read_conllu(path):
    sents, words, text = [], [], None
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("# text = "):
            text = line[9:]
        elif not line:
            if words:
                sents.append(S(words, text))
            words, text = [], None
        elif not line.startswith("#"):
            f = line.split("\t")
            if f[0].isdigit():  # skip multiword-token ranges / empty nodes
                words.append(W(f))
    if words:
        sents.append(S(words, text))
    return sents


def feats(w):
    return dict(x.split("=", 1) for x in (w.feats or "").split("|") if "=" in x)


def gold_tam(sent):
    """Gold TAM of the main clause from HDTB features. HDTB has no Aspect=Prog: progressive = auxiliary रह with
    Aspect=Perf; habitual = Aspect=Imp(erfective) participle."""
    root = next((w for w in sent.words if w.deprel == "root"), None)
    if root is None:
        return "none"
    kids = sorted((w for w in sent.words if w.head == root.id), key=lambda w: w.id)
    if root.upos not in ("VERB", "AUX"):
        cop = [w for w in kids if w.deprel in ("cop", "aux") and w.lemma in ("है", "था")]
        if cop:
            t = feats(cop[-1]).get("Tense")
            return "copula_past" if t == "Past" or cop[-1].lemma == "था" else "copula_pres"
        return "other"
    if root.lemma in ("है", "था") and root.upos == "AUX":
        return "copula_past" if feats(root).get("Tense") == "Past" or root.lemma == "था" else "copula_pres"
    group = [root] + [w for w in kids if w.id > root.id and w.deprel in ("aux", "aux:pass")]
    fs = [feats(w) for w in group]
    if any(f.get("Mood") == "Imp" for f in fs):
        return "imp"
    if any(f.get("Tense") == "Fut" for f in fs):
        return "fut"
    fin = [f.get("Tense") for w, f in zip(group, fs) if f.get("VerbForm") == "Fin" and f.get("Tense")]
    tense = fin[-1] if fin else None
    # progressive: bare stem + रहना(Aspect=Perf); a participle before रहना ("बोलता रहा") is continuative, not prog
    if any(w.lemma in ("रह", "रहना") and f.get("Aspect") == "Perf" and not fs[i].get("Aspect")
           for i, (w, f) in enumerate(zip(group[1:], fs[1:]))):
        return "prog"
    parts = [f for f in fs if f.get("VerbForm") == "Part" and f.get("Aspect")]
    if not parts:
        return "other"
    asp = parts[-1]["Aspect"]
    if asp == "Perf":
        return {"Past": "past_perf", "Pres": "pres_perf"}.get(tense, "perf")
    if asp == "Imp":
        return {"Past": "hab_past", "Pres": "hab_pres"}.get(tense, "other")
    return "other"


def score(gold, pred):
    conf = defaultdict(Counter)
    for g, p in zip(gold, pred):
        conf[g][p] += 1
    labels = sorted(set(gold) | set(pred))
    per = {}
    for c in labels:
        tp = conf[c][c]
        n_gold = sum(conf[c].values())
        n_pred = sum(conf[g][c] for g in conf)
        per[c] = {"n_gold": n_gold, "precision": round(tp / n_pred, 4) if n_pred else None,
                  "recall": round(tp / n_gold, 4) if n_gold else None}
    ev = [(g, p) for g, p in zip(gold, pred) if g in EVAL_CLASSES]
    allc = [(g, p) for g, p in zip(gold, pred) if g not in ("other", "none")]
    return {"acc_eval_classes": round(sum(g == p for g, p in ev) / max(1, len(ev)), 4), "n_eval_classes": len(ev),
            "acc_all_labelled": round(sum(g == p for g, p in allc) / max(1, len(allc)), 4), "n_all_labelled": len(allc),
            "per_class": per, "confusion": {g: dict(c) for g, c in sorted(conf.items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--splits", default="dev,test")
    ap.add_argument("--ref", default="r2.14", help="UD release tag (pinned for reproducibility)")
    ap.add_argument("--conllu-dir", default="cache/hdtb")
    ap.add_argument("--no-stanza", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.conllu_dir, exist_ok=True)
    from gen_tam_eval import hyp_tam

    sents = []
    for split in a.splits.split(","):
        path = os.path.join(a.conllu_dir, f"hi_hdtb-ud-{split}.conllu")
        if not os.path.exists(path):
            urllib.request.urlretrieve(URL.format(ref=a.ref, split=split), path)
        sents += read_conllu(path)
    gold = [gold_tam(s) for s in sents]
    print(f"[val] {len(sents)} HDTB sentences; gold: {dict(Counter(gold))}", flush=True)
    res = {"n_sentences": len(sents), "gold_dist": dict(Counter(gold)), "ud_ref": a.ref}
    res["rules_on_gold"] = score(gold, [hyp_tam(s) for s in sents])
    print("[val] rules_on_gold:", res["rules_on_gold"]["acc_eval_classes"], res["rules_on_gold"]["acc_all_labelled"], flush=True)
    if not a.no_stanza:
        import logging
        import stanza
        import torch
        from tam import spaced
        logging.getLogger("stanza").setLevel(logging.ERROR)
        nlp = stanza.Pipeline("hi", processors="tokenize,pos,lemma,depparse", verbose=False,
                              use_gpu=torch.cuda.is_available())
        docs = nlp.bulk_process([spaced(s.text) for s in sents])
        pred = [hyp_tam(d.sentences[0]) if len(d.sentences) == 1 else "multi" for d in docs]
        res["stanza_pipeline"] = score(gold, pred)
        print("[val] stanza_pipeline:", res["stanza_pipeline"]["acc_eval_classes"],
              res["stanza_pipeline"]["acc_all_labelled"], flush=True)
        with open(os.path.join(a.out, "tagger_validation_items.jsonl"), "w", encoding="utf-8") as f:
            for s, g, p in zip(sents, gold, pred):
                f.write(json.dumps({"text": s.text, "gold": g, "pred": p}, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "tagger_validation.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
