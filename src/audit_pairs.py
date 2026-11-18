"""Audit TAM pair files for known rule-bug patterns before spending GPU time on them.

    python audit_pairs.py results_tam-negatives_v3/outputs/tam_pairs_*.jsonl
"""
import json
import re
import sys
from collections import Counter

CHECKS = {
    "pos==neg": lambda p: p["pos"] == p["neg"],
    "copula+ta (थाता/हैता)": lambda p: re.search(r"(था|थी|थे|थीं|है|हैं)(ता|ती|ते)(\s|[।?!,.]|$)", p["neg"]),
    "होती हो / होता हो": lambda p: re.search(r"हो(ता|ती|ते) हो(\s|[।?!,.]|$)", p["neg"]),
    "कर जाता (passive on light verb)": lambda p: re.search(r"(कर|दे|ले|रख) जा(ता|ती|ते)", p["neg"])
                                                  and not re.search(r"(कर|दे|ले|रख) जा(ता|ती|ते)", p["pos"]),
    "passive lost (जा/गया removed)": lambda p: re.search(r"(या|यी|ये|ई|ए) (गया|गई|गयी|गए|गये|जा रहा|जा रही|जा रहे)", p["pos"])
                                               and not re.search(r" (जा(ता|ती|ते|एगा|एगी|एंगे)?|गया|गई|गयी|गए|गये)(\s|[।?!,.]|$)", p["neg"]),
    "ने left in non-perfective": lambda p: p["rule"] == "perf" and " ने " in p["neg"]
                                           and not re.search(r"(या|यी|ये|ई|ए) (था|थी|थे|है|हैं)", p["neg"]),
    "length jump >4 words": lambda p: abs(len(p["pos"].split()) - len(p["neg"].split())) > 4,
}


def diff(a, b):
    wa, wb = a.split(), b.split()
    i = 0
    while i < min(len(wa), len(wb)) and wa[i] == wb[i]:
        i += 1
    j = 0
    while j < min(len(wa), len(wb)) - i and wa[-1 - j] == wb[-1 - j]:
        j += 1
    return " ".join(wa[i:len(wa) - j]), " ".join(wb[i:len(wb) - j])


for path in sys.argv[1:]:
    pairs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    print(f"\n=== {path}: {len(pairs)} pairs, en_ok {sum(bool(p.get('en_ok')) for p in pairs)}")
    print("rules:", dict(Counter(p["rule"] for p in pairs)))
    for name, f in CHECKS.items():
        hits = [p for p in pairs if f(p)]
        print(f"  {name}: {len(hits)}")
        for p in hits[:3]:
            print("     ", " -> ".join(diff(p["pos"], p["neg"])), f"[{p['rule']}]")
    print("  top edits:")
    for (a, b), c in Counter(diff(p["pos"], p["neg"]) for p in pairs).most_common(12):
        print(f"     {c:4d}  {a} -> {b}")
