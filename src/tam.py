"""Step 5 of the methodology doc: TAM-only negatives for Hindi references.

Stanza finds the main verb group (root VERB + its following AUX words); simple rules
rewrite only Tense/Aspect/Mood, keeping gender/number from the original participle.
spaCy classifies the English source's TAM so only pairs whose correct TAM is clear are kept.

Rules (doc table):
  prog      जा रहा था   -> जाता था      progressive -> habitual
  perf      गया         -> जाता था      perfective  -> habitual (drops ने)
  pres_perf खा लिया है  -> खा लिया था   present perfect -> past perfect
  fut       आएगा        -> आता है       future -> present
  imp       जाओ         -> जाते हो      imperative -> indicative
"""
import re

PROG = {"रहा", "रही", "रहे", "रहीं"}
PAST = {"था", "थी", "थे", "थीं"}
PRES = {"है", "हैं", "हूँ", "हूं", "हो"}
HAB = {"m.sg": "ता", "f.sg": "ती", "m.pl": "ते", "f.pl": "ती"}
PAST_AUX = {"m.sg": "था", "f.sg": "थी", "m.pl": "थे", "f.pl": "थीं"}
NE_PRON = {"मैंने": "मैं", "हमने": "हम", "तुमने": "तुम", "आपने": "आप", "उसने": "वह", "इसने": "यह",
           "उन्होंने": "वे", "इन्होंने": "ये", "किसने": "कौन", "तूने": "तू"}
# future suffix -> (agreement, present auxiliary); longest first
FUT = [("ूँगा", "m.sg", "हूँ"), ("ूंगा", "m.sg", "हूँ"), ("ूँगी", "f.sg", "हूँ"), ("ूंगी", "f.sg", "हूँ"),
       ("ेंगे", "m.pl", "हैं"), ("एंगे", "m.pl", "हैं"), ("ेंगी", "f.pl", "हैं"), ("एंगी", "f.pl", "हैं"),
       ("ोगे", "m.pl", "हो"), ("ओगे", "m.pl", "हो"), ("ोगी", "f.sg", "हो"), ("ओगी", "f.sg", "हो"),
       ("ेगा", "m.sg", "है"), ("एगा", "m.sg", "है"), ("ेगी", "f.sg", "है"), ("एगी", "f.sg", "है")]
HO_FUT = {"होगा": ("m.sg", "है"), "होगी": ("f.sg", "है"), "होंगे": ("m.pl", "हैं"), "होंगी": ("f.pl", "हैं"),
          "होऊँगा": ("m.sg", "हूँ"), "होऊँगी": ("f.sg", "हूँ")}
COPULA = (PAST | PRES) - {"हो"}
AMBIGUOUS = -1  # passive_index: untagged जा/गया after an -ा participle (भेजा गया passive vs खा गया compound)
GAYA = {"गया", "गई", "गयी", "गए", "गये", "गईं"}
LIGHT_GO = {"चला", "चली", "चले", "चलीं"}  # चला गया = compound "went away", not passive
BAD_NEG = re.compile(r"(था|थी|थे|थीं|है|हैं)(ता|ती|ते)(\s|[।?!,.]|$)")  # copula given a habitual suffix


def passive_index(group):
    """Index of the passive जा/गया auxiliary in the verb group, or None.

    Only a जा/गया-family word counts (Stanza sometimes tags रहा as aux:pass). Without an aux:pass tag it
    must follow a -या/-ई/-ए participle (किया गया, दिया गया), which excludes compounds like हो गया / चला गया.
    """
    for k in range(1, len(group)):
        w, prev = group[k], group[k - 1].text
        if w.text != "जा" and w.text not in GAYA:
            continue
        if prev in LIGHT_GO:
            return None
        if w.deprel == "aux:pass" or re.search(r"(या|यी|ये|ई|ए)$", prev):
            return k
        if re.search(r"(ा|ी|े)$", prev):
            return AMBIGUOUS
        return None
    return None


# Hindi class -> English source classes that make it unambiguous
EN_COMPAT = {"prog": {"prog"}, "perf": {"past_simple"}, "pres_perf": {"pres_perf"}, "fut": {"fut"}, "imp": {"imp"}}


def agreement(word):
    for suf, agr in (("ीं", "f.pl"), ("ी", "f.sg"), ("े", "m.pl"), ("ा", "m.sg")):
        if word.endswith(suf):
            return agr
    return "m.sg"


def _feats(w):
    return dict(f.split("=", 1) for f in (w.feats or "").split("|") if "=" in f)


# agreement of the nominative form that replaces a fused ergative pronoun (gender of वह/मैं is unknown: masculine)
NE_PRON_AGR = {"मैंने": "m.sg", "हमने": "m.pl", "तुमने": "m.pl", "आपने": "m.pl", "उसने": "m.sg", "इसने": "m.sg",
               "उन्होंने": "m.pl", "इन्होंने": "m.pl", "किसने": "m.sg", "तूने": "m.sg"}


def ergative_subject_agreement(sent, root):
    """Agreement of the ergative (ने) subject of `root`, or None if there is none.

    In a perfective clause with ने the verb agrees with the object; once the clause is made habitual and ने is
    dropped, the subject is nominative and the verb must agree with it (fix found by the 2026-11-17 LLM
    grammaticality check: 'वे ... करता था' -> 'वे ... करते थे')."""
    for w in sent.words:
        if w.text in NE_PRON_AGR and (w.head == root.id or w.deprel.startswith("nsubj")):
            return NE_PRON_AGR[w.text]
    for w in sent.words:
        if w.head != root.id or not w.deprel.startswith("nsubj"):
            continue
        sub, frontier = [], [w.id]           # whole subject subtree (ने may hang on a conjunct or on दोनों)
        while frontier:
            kids = [c for c in sent.words if c.head in frontier]
            sub += kids
            frontier = [c.id for c in kids]
        if not any(c.text == "ने" for c in sub):
            continue
        f = _feats(w)
        coord = any(c.deprel == "conj" for c in sub) or any(c.text in ("दोनों", "सभी", "सब") for c in sub)
        plural = f.get("Number") == "Plur" or coord
        fem = f.get("Gender") == "Fem" and not coord
        return ("f." if fem else "m.") + ("pl" if plural else "sg")
    return None


def verb_group(sent):
    """Main-clause verb group: root VERB plus the AUX words right after it that depend on it."""
    root = next((w for w in sent.words if w.deprel == "root"), None)
    # Copula (था/है) as the main verb has no habitual form; हो is excluded because it is also "become".
    if root is None or root.upos != "VERB" or root.text in COPULA or (root.lemma or "") in ("था", "है"):
        return None
    group = [root]
    for w in sent.words[root.id:]:            # words are 1-indexed; this starts after root
        if w.head == root.id and (w.upos == "AUX" or w.deprel in ("compound", "aux", "aux:pass")):
            group.append(w)
        else:
            break
    return group


def classify(group):
    root, auxs = group[0], [w.text for w in group[1:]]
    if any(a in PROG for a in auxs):
        return "prog"
    addressee_only = all(w.text in ("तुम", "आप", "तू") for w in root._sent.words
                         if w.head == root.id and w.deprel.startswith("nsubj"))
    if _feats(root).get("Mood") == "Imp" or (
            not auxs and addressee_only and root.text.endswith(("ओ", "िए", "इए", "िये", "इये"))):
        return "imp"
    if not auxs and (root.text in HO_FUT or any(root.text.endswith(s) for s, _, _ in FUT)):
        return "fut"
    tense = auxs[-1] if auxs and auxs[-1] in PRES | PAST else None
    participle = group[-2].text if tense else group[-1].text
    # Perfective participle: ends in ा/ी/े/ीं but is not habitual/modal (-ता, सकता) or infinitive (-ना).
    if not re.search(r"(ा|ी|े|ीं)$", participle) or re.search(r"(ता|ती|ते|तीं|ना|नी|ने)$", participle):
        return None
    if tense in PRES:
        return "pres_perf"
    if tense in PAST:
        return None                            # past perfect: no rule
    return "perf"


def _stem(root):
    lemma = root.lemma or root.text
    return lemma[:-2] if lemma.endswith("ना") and len(lemma) > 2 else lemma


def _span(group):
    toks = [w.parent if getattr(w, "parent", None) is not None else w for w in group]
    return toks[0].start_char, toks[-1].end_char


PUNCT = re.compile(r"\s*([।?!,])")


def spaced(text):
    """Stanza glues the danda to the verb (खाया।); parse a copy with punctuation spaced out."""
    return PUNCT.sub(r" \1", text).strip()


def unspaced(text, original):
    return text if " ।" in original else re.sub(r" ([।?!,])", r"\1", text)


def negative(sent_text, sent):
    """Return (tam_class, negative_text) or (None, None) if no rule applies.

    `sent_text` must be the exact string Stanza parsed (use `spaced`)."""
    for w in sent.words:
        w._sent = sent
    group = verb_group(sent)
    if not group:
        return None, None
    cls = classify(group)
    if cls is None:
        return None, None
    root, auxs = group[0], group[1:]
    stem = _stem(root)
    k = passive_index(group) if cls in ("prog", "perf") else None
    if k == AMBIGUOUS:
        return None, None                      # skip rather than risk a voice change
    passive = k is not None
    # Passive keeps every word before जा and puts जा in the habitual (voice unchanged):
    # किया जा रहा है -> किया जाता है ; कर दिया गया -> कर दिया जाता था
    head = (" ".join(w.text for w in group[:k]) + " जा") if passive else stem
    if cls == "prog":
        agr = agreement(next(w.text for w in auxs if w.text in PROG))
        tense = [w.text for w in auxs if w.text in PAST | PRES]
        new = head + HAB[agr] + (" " + tense[-1] if tense else "")
    elif cls == "perf":
        agr = agreement(group[-1].text)
        if not passive:  # ने will be dropped below: agree with the (now nominative) subject, not the object
            agr = ergative_subject_agreement(sent, root) or agr
        new = head + HAB[agr] + " " + PAST_AUX[agr]
    elif cls == "pres_perf":
        agr = agreement(group[-2].text)
        new = " ".join(w.text for w in group[:-1]) + " " + PAST_AUX["m.pl" if auxs[-1].text in {"हैं", "हो"} and agr == "m.sg" else agr]
    elif cls == "fut":
        if root.text in HO_FUT:
            agr, aux = HO_FUT[root.text]
            new = "हो" + HAB[agr] + " " + aux
        else:
            suf = next((s for s in FUT if root.text.endswith(s[0])), None)
            new = stem + HAB[suf[1]] + " " + suf[2]
    else:  # imp
        t = root.text
        if t.endswith(("ओ", "ो")):
            new = stem + HAB["m.pl"] + " हो"
        elif t.endswith(("इए", "िए", "िये", "इये", "िएगा")):
            new = stem + HAB["m.pl"] + " हैं"
        else:
            new = stem + HAB["m.sg"] + " है"
    a, b = _span(group)
    if a is None or b is None:
        return None, None
    out = sent_text[:a] + new + sent_text[b:]
    if cls == "perf" and not passive and "ने" in out:   # habitual subjects take no ने
        for k, v in NE_PRON.items():
            if re.search(rf"(^|\s){k}(\s|$)", out):
                out = re.sub(rf"(^|\s){k}(?=\s|$)", rf"\g<1>{v}", out, count=1)
                break
        else:
            # an oblique plural subject (सदस्यों ने, इन उपदेशों ने) would stay oblique without ने: skip the item
            if re.search(r"ों\s+ने(?=\s)", out):
                return None, None
            out = re.sub(r"\s+ने(?=\s)", "", out, count=1)
    if out == sent_text or BAD_NEG.search(out):
        return None, None
    return cls, out


def english_tam(doc):
    """TAM of the English main verb: prog | pres_perf | past_perf | fut | past_simple | pres_simple | imp | None."""
    root = next((t for t in doc if t.dep_ == "ROOT"), None)
    if root is None or root.pos_ not in ("VERB", "AUX"):
        return None
    aux = [c for c in root.children if c.dep_ in ("aux", "auxpass")]
    lem = {a.lemma_.lower() for a in aux} | {a.text.lower() for a in aux}
    if lem & {"will", "shall", "'ll"}:
        return "fut"
    if root.tag_ == "VBG" and "be" in lem:
        return "prog"
    if root.tag_ == "VBN" and "have" in lem:
        return "past_perf" if "had" in lem else "pres_perf"
    if root.tag_ == "VBD" and not aux:
        return "past_simple"
    if root.tag_ in ("VBZ", "VBP") and not aux:
        return "pres_simple"
    if root.tag_ == "VB" and not aux and not any(c.dep_ in ("nsubj", "nsubjpass", "expl") for c in root.children):
        return "imp"
    return None


def build_pairs(en_lines, hi_lines, nlp_hi, nlp_en):
    """Yield dicts with src, pos, neg, rule, en_tam, en_ok for every reference a rule applies to."""
    hi_sp = [spaced(h) for h in hi_lines]
    hi_docs = nlp_hi.bulk_process(hi_sp) if hasattr(nlp_hi, "bulk_process") else [nlp_hi(h) for h in hi_sp]
    en_docs = list(nlp_en.pipe(en_lines, batch_size=64))
    out = []
    for en, hi, hs, hd, ed in zip(en_lines, hi_lines, hi_sp, hi_docs, en_docs):
        if len(hd.sentences) != 1:
            continue                           # keep single-sentence references only
        cls, neg = negative(hs, hd.sentences[0])
        if cls is None:
            continue
        neg = unspaced(neg, hi)
        et = english_tam(ed)
        out.append({"src": en, "pos": hi, "neg": neg, "rule": cls, "en_tam": et, "en_ok": et in EN_COMPAT[cls]})
    return out
