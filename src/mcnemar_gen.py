"""Exact McNemar test between two systems' generation-TAM correctness on the same items.
    python mcnemar_gen.py A_items.jsonl:tam_sft B_items.jsonl:tam_po
"""
import json, sys
from math import comb
from gen_tam_eval import GOLD_OK

def load(spec, sets=None):
    path, key = spec.rsplit(":", 1)
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return [(r["src"], r["gold"], r[key]) for r in rows if sets is None or r["set"] in sets]

def main(a, b, sets=None):
    """sets: only items from these test sets (runs that also scored OOD sets have extra items)."""
    A, B = load(a, sets), load(b, sets)
    assert [x[0] for x in A] == [x[0] for x in B], "item order differs"
    ok = lambda g, t: t in GOLD_OK[g]
    b01 = sum(ok(g, ta) and not ok(g, tb) for (_, g, ta), (_, _, tb) in zip(A, B))
    b10 = sum(not ok(g, ta) and ok(g, tb) for (_, g, ta), (_, _, tb) in zip(A, B))
    n = b01 + b10
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(b01, b10) + 1)) / 2 ** n) if n else 1.0
    return {"A_only_correct": b01, "B_only_correct": b10, "p_exact": round(p, 5)}

if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1], sys.argv[2])))
