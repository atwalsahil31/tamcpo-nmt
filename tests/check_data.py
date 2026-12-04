"""Consistency checks for the released data (CPU only, standard library).

Run: python tests/check_data.py
Checks every JSONL file under data/ for its schema, that `pos` and `neg` differ, that `rule` is one of the five TAM
rules, and that the Hindi TAM challenge set matches data/hindi_tam_challenge/stats.json (including the 1,003
English-verified items quoted in the README)."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RULES = {"perf", "prog", "pres_perf", "fut", "imp"}
PAIR_KEYS = {"src", "pos", "neg", "rule", "en_tam", "en_ok"}
QUALITY_KEYS = {"src", "ref", "pos", "neg", "kiwi_pos", "kiwi_neg", "n_unique", "rule"}
errors = []


def load(path):
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                errors.append(f"{path.relative_to(ROOT)}:{i}: invalid JSON ({e})")
    return rows


def check_pairs(path, keys):
    rows = load(path)
    rel = path.relative_to(ROOT)
    for i, r in enumerate(rows, 1):
        if set(r) != keys:
            errors.append(f"{rel}:{i}: keys {sorted(r)} != {sorted(keys)}")
            continue
        if not all(isinstance(r[k], str) and r[k].strip() for k in ("src", "pos", "neg")):
            errors.append(f"{rel}:{i}: empty src/pos/neg")
        if r["pos"] == r["neg"]:
            errors.append(f"{rel}:{i}: pos and neg are identical")
        if keys == PAIR_KEYS and r["rule"] not in RULES:
            errors.append(f"{rel}:{i}: unknown rule {r['rule']!r}")
        if keys == PAIR_KEYS and not isinstance(r["en_ok"], bool):
            errors.append(f"{rel}:{i}: en_ok is not a boolean")
    return rows


counts = {}
for path in sorted((ROOT / "data").rglob("*.jsonl")):
    keys = QUALITY_KEYS if path.parent.name == "quality" else PAIR_KEYS
    counts[path.relative_to(ROOT).as_posix()] = check_pairs(path, keys)

stats = json.loads((ROOT / "data/hindi_tam_challenge/stats.json").read_text(encoding="utf-8"))
verified = 0
for name in ("challenge", "flores_dev"):
    rows = counts[f"data/hindi_tam_challenge/{name}.jsonl"]
    ok = [r for r in rows if r.get("en_ok")]
    verified += len(ok)
    expect = stats[name]
    if len(rows) != expect["pairs"]:
        errors.append(f"{name}: {len(rows)} pairs, stats.json says {expect['pairs']}")
    if len(ok) != expect["en_verified"]:
        errors.append(f"{name}: {len(ok)} English-verified, stats.json says {expect['en_verified']}")
    if dict(Counter(r["rule"] for r in rows)) != expect["by_rule"]:
        errors.append(f"{name}: rule counts differ from stats.json")
if verified != 1003:
    errors.append(f"challenge set has {verified} English-verified items, README says 1,003")
if len(counts["data/quality/quality_pairs.jsonl"]) != 3378:
    errors.append("quality_pairs.jsonl does not have the 3,378 pairs quoted in the README")

for name, rows in counts.items():
    print(f"{len(rows):6d}  {name}")
if errors:
    print(f"\n{len(errors)} problem(s):", *errors[:50], sep="\n  ")
    sys.exit(1)
print("\nAll data checks passed.")
