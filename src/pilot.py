"""Step 4 pilot of the methodology doc (+ Baseline 0 scores).

1. TAM negatives (Step 5 rules) for FLORES-200 dev Hindi references.
2. Contrastive accuracy of IndicTrans2-1B: does log P(correct | src) beat log P(TAM-wrong | src)?
3. Baseline 0: IndicTrans2-1B En->Hi and Hi->En on FLORES-200 devtest (+ IN22-Gen/Conv if accessible).
4. 200 En->Hi outputs with an automatic TAM-mismatch flag, for the manual check.
5. pilot_report.md with the decision rule (<90% go; >95% shift focus to the 8B LLM track).

    python pilot.py --out outputs [--n-dev 997] [--n-manual 200]
"""
import argparse
import csv
import inspect
import json
import os
import tarfile
import urllib.request
from collections import defaultdict

import torch

FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
EN2HI = "ai4bharat/indictrans2-en-indic-1B"
HI2EN = "ai4bharat/indictrans2-indic-en-1B"
TARGETS = {"flores_devtest": (59.6, 67.5), "in22_gen": (56.7, 65.4), "in22_conv": (49.6, 60.1)}  # chrF++ (En->Hi, Hi->En)


def flores(split, lang, cache="cache"):
    # dl.fbaipublicfiles.com's TLS certificate expired (2026-11-12): prefer the copy in an attached Kaggle dataset
    import glob
    hit = sorted(glob.glob(f"/kaggle/input/**/{lang}.{split}", recursive=True))
    if not hit and os.path.isdir("/kaggle/input"):
        print("[pilot] no FLORES copy under /kaggle/input:", glob.glob("/kaggle/input/**/*flores*", recursive=True)[:20], flush=True)
    if hit:
        with open(hit[0], encoding="utf-8") as f:
            return [l.rstrip("\n") for l in f]
    root = os.path.join(cache, "flores200_dataset")
    if not os.path.isdir(root):
        os.makedirs(cache, exist_ok=True)
        tgz = os.path.join(cache, "flores200.tar.gz")
        urllib.request.urlretrieve(FLORES_URL, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(cache, filter="data")
    with open(os.path.join(root, split, f"{lang}.{split}"), encoding="utf-8") as f:
        return [l.rstrip("\n") for l in f]


NTREX_URL = "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/main/NTREX-128/newstest2019-{}.txt"


def ntrex(cache="cache"):
    """NTREX-128 (news, 1,997 sentences): English source + Hindi reference. Eval-only OOD set."""
    os.makedirs(cache, exist_ok=True)
    out = []
    for part in ("src.eng", "ref.hin"):
        fn = os.path.join(cache, f"ntrex.{part}.txt")
        if not os.path.exists(fn):
            urllib.request.urlretrieve(NTREX_URL.format(part), fn)
        with open(fn, encoding="utf-8-sig") as f:
            out.append([l.rstrip("\n") for l in f])
    assert len(out[0]) == len(out[1]), "NTREX src/ref length mismatch"
    return out[0], out[1]


def in22(name):
    try:
        from datasets import load_dataset
        dd = load_dataset(f"ai4bharat/{name}", token=os.environ.get("HF_TOKEN"))
        ds = dd["test"] if "test" in dd else next(iter(dd.values()))
        cols = ds.column_names
        en = next(c for c in cols if c.startswith("eng_Latn"))
        hi = next(c for c in cols if c.startswith("hin_Deva"))
        return list(ds[en]), list(ds[hi])
    except Exception as e:  # noqa: BLE001
        print(f"[pilot] {name} unavailable: {type(e).__name__}: {e}")
        return None


class IT2:
    """IndicTrans2 wrapper: translation (beam 5) and forced-decoding log-likelihood."""

    def __init__(self, name, src, tgt, device, dtype=torch.float16):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        try:
            from IndicTransToolkit.processor import IndicProcessor
        except ImportError:
            from IndicTransToolkit import IndicProcessor
        self.tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(name, trust_remote_code=True,
                                                           torch_dtype=dtype).to(device).eval()
        self.ip = IndicProcessor(inference=True)
        self.ip_len = IndicProcessor(inference=True)  # separate instance: only used to measure lengths
        self.src, self.tgt, self.device = src, tgt, device

    def _src(self, texts):
        return self.ip.preprocess_batch(texts, src_lang=self.src, tgt_lang=self.tgt)

    def _tgt(self, texts):
        if "is_target" in inspect.signature(self.ip.preprocess_batch).parameters:
            return self.ip.preprocess_batch(texts, src_lang=self.tgt, tgt_lang=self.src, is_target=True)
        # Older toolkit: preprocess as a source and drop the two language tags it prepends.
        return [" ".join(t.split()[2:]) for t in self.ip.preprocess_batch(texts, src_lang=self.tgt, tgt_lang=self.src)]

    def _groups(self, texts, bs):
        """Batches of indices whose preprocessed sources have the same token length.

        IndicTrans2's remote modelling code mishandles padded encoder inputs under current transformers
        (short sentences in mixed-length batches loop until max_length: 275/1503 IN22-Conv outputs at bs=32,
        0 at bs=1). Equal-length batches need no padding, so results match bs=1 exactly.
        """
        pre = self.ip_len.preprocess_batch(texts, src_lang=self.src, tgt_lang=self.tgt)
        lens = [len(x) for x in self.tok(pre, truncation=True)["input_ids"]]
        by = defaultdict(list)
        for i, n in enumerate(lens):
            by[n].append(i)
        return [g[j:j + bs] for _, g in sorted(by.items()) for j in range(0, len(g), bs)]

    @torch.no_grad()
    def translate(self, texts, bs=32, beams=5, use_cache=True):
        out = [None] * len(texts)
        for idx in self._groups(texts, bs):
            enc = self.tok(self._src([texts[i] for i in idx]), truncation=True, padding="longest",
                           return_tensors="pt", return_attention_mask=True).to(self.device)
            assert bool(enc["attention_mask"].all()), "padding in an equal-length batch"
            gen = self.model.generate(**enc, use_cache=use_cache, min_length=0, max_length=256, num_beams=beams)
            with self.tok.as_target_tokenizer():
                dec = self.tok.batch_decode(gen.detach().cpu().tolist(), skip_special_tokens=True,
                                            clean_up_tokenization_spaces=True)
            for i, h in zip(idx, self.ip.postprocess_batch(dec, lang=self.tgt)):
                out[i] = h
        return out

    @torch.no_grad()
    def loglik(self, srcs, tgts, bs=32):
        """Sum and mean token log-probabilities of each target given its source."""
        sums, means = [0.0] * len(srcs), [0.0] * len(srcs)
        for idx in self._groups(srcs, bs):  # no encoder padding (see _groups); decoder end-padding is masked
            enc = self.tok(self._src([srcs[i] for i in idx]), truncation=True, padding="longest",
                           return_tensors="pt").to(self.device)
            with self.tok.as_target_tokenizer():
                lab = self.tok(self._tgt([tgts[i] for i in idx]), truncation=True, padding="longest",
                               return_tensors="pt")["input_ids"].to(self.device)
            mask = lab != self.tok.pad_token_id
            labels = lab.masked_fill(~mask, -100)
            logits = self.model(**enc, labels=labels).logits.float()
            lp = torch.log_softmax(logits, -1).gather(-1, lab.unsqueeze(-1)).squeeze(-1) * mask
            for i, s_, m_ in zip(idx, lp.sum(1).tolist(), (lp.sum(1) / mask.sum(1)).tolist()):
                sums[i], means[i] = s_, m_
        return sums, means


def scores(hyps, refs):
    from sacrebleu.metrics import BLEU, CHRF
    return {"bleu": round(BLEU().corpus_score(hyps, [refs]).score, 2),
            "chrf": round(CHRF().corpus_score(hyps, [refs]).score, 2),
            "chrf++": round(CHRF(word_order=2).corpus_score(hyps, [refs]).score, 2), "n": len(hyps)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--n-dev", type=int, default=997)
    ap.add_argument("--n-test", type=int, default=100000)
    ap.add_argument("--n-manual", type=int, default=200)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    n_gpu = torch.cuda.device_count()
    dev0, dev1 = ("cuda:0", f"cuda:{n_gpu - 1}") if n_gpu else ("cpu", "cpu")
    report = {}

    # ---- 1. TAM negatives (Step 5) on FLORES dev
    import logging
    import spacy
    import stanza
    from tam import build_pairs, classify, verb_group, spaced
    logging.getLogger("stanza").setLevel(logging.ERROR)
    nlp_hi = stanza.Pipeline("hi", processors="tokenize,pos,lemma,depparse", verbose=False,
                             use_gpu=bool(n_gpu))
    nlp_en = spacy.load("en_core_web_sm")
    en_dev, hi_dev = flores("dev", "eng_Latn")[:a.n_dev], flores("dev", "hin_Deva")[:a.n_dev]
    pairs = build_pairs(en_dev, hi_dev, nlp_hi, nlp_en)
    with open(os.path.join(a.out, "tam_pairs.jsonl"), "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[pilot] {len(pairs)} TAM pairs from {len(hi_dev)} FLORES dev references")

    # ---- 2. Contrastive accuracy
    en2hi = IT2(EN2HI, "eng_Latn", "hin_Deva", dev0)
    srcs = [p["src"] for p in pairs]
    pos_s, pos_m = en2hi.loglik(srcs, [p["pos"] for p in pairs])
    neg_s, neg_m = en2hi.loglik(srcs, [p["neg"] for p in pairs])
    by = defaultdict(lambda: [0, 0])
    for p, ps, ns, pm, nm in zip(pairs, pos_s, neg_s, pos_m, neg_m):
        p.update(pos_lp=ps, neg_lp=ns, correct=ps > ns, correct_norm=pm > nm)
        for key in ("all", p["rule"]) + (("en_verified",) if p["en_ok"] else ()):
            by[key][0] += p["correct"]
            by[key][1] += 1
    report["contrastive"] = {k: {"acc": round(c / n, 4), "n": n} for k, (c, n) in sorted(by.items())}
    report["contrastive_len_norm_all"] = round(sum(p["correct_norm"] for p in pairs) / max(1, len(pairs)), 4)
    with open(os.path.join(a.out, "tam_pairs_scored.jsonl"), "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print("[pilot] contrastive:", json.dumps(report["contrastive"]))

    # ---- 3. Baseline 0
    sets = {"flores_devtest": (flores("devtest", "eng_Latn")[:a.n_test], flores("devtest", "hin_Deva")[:a.n_test])}
    for name, key in (("IN22-Gen", "in22_gen"), ("IN22-Conv", "in22_conv")):
        d = in22(name)
        if d:
            sets[key] = (d[0][:a.n_test], d[1][:a.n_test])
    hyps_enhi = {}
    report["baseline"] = {}
    for key, (en, hi) in sets.items():
        hyps_enhi[key] = en2hi.translate(en)
        report["baseline"][f"{key}/en-hi"] = {**scores(hyps_enhi[key], hi), "paper_chrf++": TARGETS[key][0]}
        print("[pilot]", key, "en-hi", report["baseline"][f"{key}/en-hi"])
    del en2hi
    torch.cuda.empty_cache()
    hi2en = IT2(HI2EN, "hin_Deva", "eng_Latn", dev1)
    for key, (en, hi) in sets.items():
        h = hi2en.translate(hi)
        report["baseline"][f"{key}/hi-en"] = {**scores(h, en), "paper_chrf++": TARGETS[key][1]}
        print("[pilot]", key, "hi-en", report["baseline"][f"{key}/hi-en"])
        with open(os.path.join(a.out, f"hyp_{key}_hi-en.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(h) + "\n")
    for key, h in hyps_enhi.items():
        with open(os.path.join(a.out, f"hyp_{key}_en-hi.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(h) + "\n")

    # ---- 4. Manual-check sheet: 200 En->Hi outputs with an automatic TAM-mismatch flag
    en, hi = sets["flores_devtest"]
    n = min(a.n_manual, len(en))
    hy = hyps_enhi["flores_devtest"][:n]
    ref_docs = nlp_hi.bulk_process([spaced(x) for x in hi[:n]])
    hyp_docs = nlp_hi.bulk_process([spaced(x) for x in hy])

    def tam_of(doc):
        if len(doc.sentences) != 1:
            return None
        g = verb_group(doc.sentences[0])
        if not g:
            return None
        for w in doc.sentences[0].words:
            w._sent = doc.sentences[0]
        return classify(g) or "other"

    flagged = 0
    with open(os.path.join(a.out, "manual_check_200.tsv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["id", "source_en", "reference_hi", "indictrans2_hi", "ref_tam", "hyp_tam", "auto_flag", "human_tam_error(y/n)"])
        for i, (s, r, h, rd, hd) in enumerate(zip(en, hi, hy, ref_docs, hyp_docs)):
            rt, ht = tam_of(rd), tam_of(hd)
            flag = rt is not None and ht is not None and rt != ht
            flagged += flag
            w.writerow([i, s, r, h, rt, ht, "CHECK" if flag else "", ""])
    report["manual_sheet"] = {"rows": n, "auto_flagged_tam_mismatch": flagged}

    # ---- 5. Decision rule
    acc = report["contrastive"].get("en_verified", report["contrastive"].get("all", {})).get("acc")
    if acc is None:
        decision = "No TAM pairs were produced; check the Stanza rules."
    elif acc < 0.90:
        decision = f"Contrastive accuracy {acc:.1%} < 90%: headroom exists. Proceed with IndicTrans2 (Steps 5-10), pending the manual check."
    elif acc > 0.95:
        decision = f"Contrastive accuracy {acc:.1%} > 95%: little headroom in IndicTrans2. Shift main focus to the 8B LLM track."
    else:
        decision = f"Contrastive accuracy {acc:.1%} is between 90% and 95%: borderline. Let the manual check of real outputs decide."
    report["decision"] = decision
    with open(os.path.join(a.out, "pilot_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    lines = ["# Step 4 pilot: TAM contrastive test + Baseline 0", "", f"**Decision:** {decision}", "",
             "## Contrastive accuracy (IndicTrans2-1B En->Hi, FLORES-200 dev)", "",
             "| subset | accuracy | n |", "|---|---|---|"]
    lines += [f"| {k} | {v['acc']:.1%} | {v['n']} |" for k, v in report["contrastive"].items()]
    lines += ["", f"Length-normalised accuracy (all): {report['contrastive_len_norm_all']:.1%}", "",
              "## Baseline 0 (sacreBLEU default tokenisation)", "", "| set/direction | BLEU | chrF++ | paper chrF++ | n |",
              "|---|---|---|---|---|"]
    lines += [f"| {k} | {v['bleu']} | {v['chrf++']} | {v['paper_chrf++']} | {v['n']} |" for k, v in report["baseline"].items()]
    lines += ["", f"Manual sheet: `manual_check_200.tsv`, {n} rows, {flagged} auto-flagged TAM mismatches (fill the last column)."]
    with open(os.path.join(a.out, "pilot_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
