"""Run pref_train.py evaluation-only (--epochs 0) for several attached adapters in one Kaggle kernel.

    python multi_eval.py --out outputs --runs "s43:po_tam_cpo_s43_ood2:data/a.jsonl,data/b.jsonl" "..." -- --eval gen
Each run is <adapter substring>:<tag>:<comma list of pair files>; args after -- go to every pref_train call.
"""
import argparse
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--runs", nargs="+", required=True)
    a, rest = ap.parse_known_args()
    rest = [x for x in rest if x != "--"]
    bad = 0
    for run in a.runs:
        sub, tag, pairs = run.split(":", 2)
        cmd = [sys.executable, "pref_train.py", "--out", a.out, "--adapter", f"auto:{sub}", "--epochs", "0",
               "--tag", tag, "--tam-pairs", *pairs.split(",")] + rest
        print("[multi]", " ".join(cmd), flush=True)
        bad += subprocess.run(cmd).returncode != 0
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
