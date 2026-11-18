"""Build a Kaggle kernel (code embedded) in kaggle_kernel/ for one of the project's run profiles.

    python make_kaggle.py                                      # Step 4 pilot (pilot.py)
    python make_kaggle.py --script baseline_in22.py            # IN22 Baseline 0 only
    python make_kaggle.py --profile llm -- --stages data,base  # LLM track (llm_track.py), args after --
    kaggle kernels push -p kaggle_kernel

HF_TOKEN is embedded in the (private) kernel unless --no-embed-token is given, in which case the
kernel reads a Kaggle secret named HF_TOKEN (attach it to the notebook once in the Kaggle UI).
"""
import argparse
import base64
import io
import json
import os
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))

PROFILES = {
    "pilot": {
        "kernel": "tam-hindi-pilot",
        "files": ["tam.py", "pilot.py", "baseline_in22.py", "diag_decode.py", "contrastive_it2.py",
                  "data/tam_pairs_flores_dev.jsonl", "data/tam_pairs_challenge.jsonl"],
        "scripts": ["pilot.py", "baseline_in22.py", "diag_decode.py", "contrastive_it2.py"],
        # IndicTrans2's remote modelling code predates transformers 5.
        "setup": [
            "pip install -q -c /tmp/pins.txt 'transformers==4.51.3' IndicTransToolkit stanza spacy sacrebleu sentencepiece datasets",
            "python -m spacy download en_core_web_sm -q",
            "python -c 'import stanza; stanza.download(\"hi\", processors=\"tokenize,pos,lemma,depparse\", verbose=False)'",
        ],
    },
    "tam": {  # Step 5 at scale; CPU only (Stanza/spaCy), so it uses no GPU quota
        "kernel": "tam-negatives",
        "files": ["tam.py", "pilot.py", "llm_track.py", "tam_negatives.py"],
        "scripts": ["tam_negatives.py"],
        "gpu": False,
        "setup": [
            "pip install -q -c /tmp/pins.txt stanza spacy sacrebleu datasets",
            "python -m spacy download en_core_web_sm -q",
            "python -c 'import stanza; stanza.download(\"hi\", processors=\"tokenize,pos,lemma,depparse\", verbose=False)'",
        ],
    },
    "tagval": {  # validate the gen-TAM scorer (Stanza + hyp_tam) against UD Hindi-HDTB gold; CPU only
        "kernel": "tam-tagger-val",
        "files": ["tam.py", "gen_tam_eval.py", "validate_tagger.py"],
        "scripts": ["validate_tagger.py"],
        "gpu": False,
        "setup": [
            "pip install -q -c /tmp/pins.txt stanza",
            "python -c 'import stanza; stanza.download(\"hi\", processors=\"tokenize,pos,lemma,depparse\", verbose=False)'",
        ],
    },
    "comet": {  # CPU check that unbabel-comet + CometKiwi work (old notebook failed installing it)
        "kernel": "tam-comet-check",
        "files": ["comet_check.py"],
        "scripts": ["comet_check.py"],
        "gpu": False,
        "setup": [
            # --no-deps: comet's own pins make pip backtrack to ancient pandas/pytorch-lightning builds.
            "pip install -q --no-deps unbabel-comet",
            "pip install -q -c /tmp/pins.txt 'pytorch-lightning>=2' jsonargparse entmax sentencepiece 'transformers==4.51.3' sacrebleu",
        ],
    },
    "geneval": {  # generation-based TAM accuracy for IndicTrans2 + Llama base/SFT
        "kernel": "tam-gen-eval",
        "files": ["tam.py", "pilot.py", "llm_track.py", "gen_tam_eval.py",
                  "data/tam_pairs_flores_dev.jsonl", "data/tam_pairs_challenge.jsonl", "data/tam_pairs_flores_devtest.jsonl", "data/tam_pairs_in22_gen.jsonl", "data/tam_pairs_in22_conv.jsonl", "data/tam_pairs_ntrex.jsonl"],
        "scripts": ["gen_tam_eval.py"],
        "datasets": ["sahil31atwal/tam-llm-sft-adapter"],
        "setup": [
            "pip install -q -c /tmp/pins.txt 'transformers==4.51.3' 'peft>=0.14,<0.18' bitsandbytes accelerate "
            "IndicTransToolkit stanza sacrebleu sentencepiece datasets",
            "python -c 'import stanza; stanza.download(\"hi\", processors=\"tokenize,pos,lemma,depparse\", verbose=False)'",
        ],
    },
    "quality": {  # Step 6: SFT policy samples k candidates, CometKiwi picks best/worst
        "kernel": "tam-quality-pairs",
        "files": ["pilot.py", "llm_track.py", "quality_pairs.py"],
        "scripts": ["quality_pairs.py"],
        "datasets": ["sahil31atwal/tam-llm-sft-adapter"],
        "setup": [
            "pip install -q -c /tmp/pins.txt 'transformers==4.51.3' 'peft>=0.14,<0.18' bitsandbytes accelerate sacrebleu sentencepiece datasets",
            "pip install -q --no-deps unbabel-comet",
            "pip install -q -c /tmp/pins.txt 'pytorch-lightning>=2' jsonargparse entmax",
        ],
    },
    "po": {  # Step 7/8: preference optimisation of the SFT policy (pref_train.py)
        "kernel": "tam-pref-train",
        "files": ["tam.py", "pilot.py", "llm_track.py", "pref_train.py", "gen_tam_eval.py", "multi_eval.py",
                  "data/tam_pairs_flores_dev.jsonl", "data/tam_pairs_challenge.jsonl", "data/tam_pairs_flores_devtest.jsonl", "data/tam_pairs_in22_gen.jsonl", "data/tam_pairs_in22_conv.jsonl", "data/tam_pairs_ntrex.jsonl"],
        "scripts": ["pref_train.py", "multi_eval.py"],
        # training pairs exceed the 1 MB kernel-source cap: kaggle_datasets/pref_data -> sahil31atwal/tam-pref-data
        "datasets": ["sahil31atwal/tam-llm-sft-adapter", "sahil31atwal/tam-pref-data"],
        "setup": [
            "pip install -q -c /tmp/pins.txt 'transformers==4.51.3' 'peft>=0.14,<0.18' bitsandbytes accelerate sacrebleu sentencepiece datasets stanza",
            "python -c 'import stanza; stanza.download(\"hi\", processors=\"tokenize,pos,lemma,depparse\", verbose=False)'",
        ],
    },
    "rerank": {  # Step 9: k samples + CometKiwi reranking with the final PO adapter
        "kernel": "tam-rerank",
        "files": ["tam.py", "pilot.py", "llm_track.py", "quality_pairs.py", "gen_tam_eval.py", "rerank.py",
                  "data/tam_pairs_flores_dev.jsonl", "data/tam_pairs_challenge.jsonl"],
        "scripts": ["rerank.py"],
        "datasets": ["sahil31atwal/tam-po-adapter"],
        "setup": [
            "pip install -q -c /tmp/pins.txt 'transformers==4.51.3' 'peft>=0.14,<0.18' bitsandbytes accelerate sacrebleu sentencepiece datasets stanza",
            "pip install -q --no-deps unbabel-comet",
            "pip install -q -c /tmp/pins.txt 'pytorch-lightning>=2' jsonargparse entmax",
            "python -c 'import stanza; stanza.download(\"hi\", processors=\"tokenize,pos,lemma,depparse\", verbose=False)'",
        ],
    },
    "metrics": {  # Step 10: COMET-22 / CometKiwi / MetricX-24 + paired bootstrap over all devtest hyps
        "kernel": "tam-metrics",
        "files": ["pilot.py", "metrics.py"],
        "scripts": ["metrics.py"],
        "datasets": ["sahil31atwal/tam-hyps"],
        "setup": [
            "pip install -q -c /tmp/pins.txt 'transformers==4.51.3' sacrebleu sentencepiece datasets",
            "pip install -q --no-deps unbabel-comet",
            "pip install -q -c /tmp/pins.txt 'pytorch-lightning>=2' jsonargparse entmax",
            # the metricx repo has no setup.py: clone it and put the metricx24 package next to the scripts
            "git clone -q --depth 1 https://github.com/google-research/metricx.git /tmp/metricx && cp -r /tmp/metricx/metricx24 .",
        ],
    },
    "qe": {  # revision B6: rebuild quality pairs with MetricX-24 QE from the saved k=8 candidates, then PO
        "kernel": "tam-qe-metricx",
        "files": ["tam.py", "pilot.py", "llm_track.py", "pref_train.py", "gen_tam_eval.py", "qe_rescore.py",
                  "data/tam_pairs_flores_dev.jsonl", "data/tam_pairs_challenge.jsonl", "data/tam_pairs_flores_devtest.jsonl",
                  "data/tam_pairs_in22_gen.jsonl", "data/tam_pairs_in22_conv.jsonl"],
        "scripts": ["qe_rescore.py"],
        "datasets": ["sahil31atwal/tam-llm-sft-adapter", "sahil31atwal/tam-pref-data"],
        "setup": [
            "pip install -q -c /tmp/pins.txt 'transformers==4.51.3' 'peft>=0.14,<0.18' bitsandbytes accelerate sacrebleu sentencepiece datasets stanza",
            "python -c 'import stanza; stanza.download(\"hi\", processors=\"tokenize,pos,lemma,depparse\", verbose=False)'",
            "git clone -q --depth 1 https://github.com/google-research/metricx.git /tmp/metricx && cp -r /tmp/metricx/metricx24 .",
        ],
    },
    "judge": {  # LLM judge (Qwen2.5-32B-AWQ, vLLM, 2xT4) as second TAM rater + its own HDTB gold check
        "kernel": "tam-llm-judge",
        "files": ["llm_judge.py", "validate_tagger.py", "data/judge_items.jsonl", "data/judge_items_ntrex.jsonl"],
        "scripts": ["llm_judge.py"],
        "setup": [
            # latest vLLM (V1, TRITON_ATTN backend) runs on T4; it brings its own torch
            "pip install -q vllm && python -c 'import vllm, torch; print(vllm.__version__, torch.__version__)'",
        ],
    },
    "gram": {  # reviewer Q1: blind LLM grammaticality check of rule negatives vs reference / noise controls
        "kernel": "tam-gram-judge",
        "files": ["gram_judge.py", "data/gram_items.jsonl"],
        "scripts": ["gram_judge.py"],
        "setup": ["pip install -q vllm && python -c 'import vllm, torch; print(vllm.__version__, torch.__version__)'"],
    },
    "llm": {
        "kernel": "tam-llm-track",
        "files": ["pilot.py", "llm_track.py", "data/tam_pairs_flores_dev.jsonl", "data/tam_pairs_challenge.jsonl"],
        "scripts": ["llm_track.py"],
        "datasets": ["sahil31atwal/tam-llm-sft-adapter"],  # SFT LoRA adapter (use --adapter auto)
        "setup": [
            "pip install -q -c /tmp/pins.txt 'transformers==4.51.3' 'peft>=0.14,<0.18' bitsandbytes accelerate sacrebleu sentencepiece datasets",
        ],
    },
}

KERNEL = '''# Auto-generated by make_kaggle.py ({profile} profile).
import base64, io, os, subprocess, sys, tarfile

CODE = "{code}"
HF_TOKEN = "{token}"
ARGS = {args!r}
SETUP = {setup!r}

os.makedirs("/tmp/tam", exist_ok=True)
os.chdir("/tmp/tam")
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE))).extractall(".", filter="data")

def sh(cmd, check=True):
    print("+", cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    if check and r.returncode:
        raise SystemExit(r.returncode)

# Keep Kaggle's torch/numpy stack: other installs must not swap it.
sh("pip freeze | grep -iE '^(torch|torchvision|torchaudio|numpy|pyarrow)==' > /tmp/pins.txt; cat /tmp/pins.txt")
sh("pip uninstall -y -q tensorflow tensorflow-cpu keras jax jaxlib", check=False)
for cmd in SETUP:
    sh(cmd)
if not HF_TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient
        HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:
        print("no HF_TOKEN secret:", e)
env = dict(os.environ, HF_TOKEN=HF_TOKEN, PYTHONUNBUFFERED="1", USE_TF="0", TRANSFORMERS_NO_TF="1",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
r = subprocess.run([sys.executable, "{script}", "--out", "/kaggle/working/outputs"] + ARGS, env=env)
sys.exit(r.returncode)
'''


def build(args, embed_token, profile="pilot", script=None, kernel=None, datasets=None):
    p = PROFILES[profile]
    script = script or p["scripts"][0]
    if script not in p["scripts"]:
        raise SystemExit(f"--script must be one of {p['scripts']} for profile {profile}")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for f in p["files"]:
            t.add(os.path.join(HERE, f), f)
    out = os.path.join(HERE, "kaggle_kernel")
    os.makedirs(out, exist_ok=True)
    token = os.environ.get("HF_TOKEN", "") if embed_token else ""
    with open(os.path.join(out, "tam_pilot.py"), "w", encoding="utf-8") as f:
        f.write(KERNEL.format(code=base64.b64encode(buf.getvalue()).decode(), token=token, args=args,
                              setup=p["setup"], script=script, profile=profile))
    user = os.environ.get("KAGGLE_USERNAME", "sahil31atwal")
    name = kernel or p["kernel"]
    meta = {"id": f"{user}/{name}", "title": name, "code_file": "tam_pilot.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": p.get("gpu", True),
            "enable_internet": True, **({"machine_shape": "NvidiaTeslaT4"} if p.get("gpu", True) else {}),
            "dataset_sources": [d.replace("sahil31atwal/", f"{user}/", 1) for d in p.get("datasets", [])]
                               + ([f"{user}/flores200-en-hi"] if user != "sahil31atwal" else [])
                               + (datasets or []), "competition_sources": [], "kernel_sources": []}
    with open(os.path.join(out, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"kernel written to {out} (id {meta['id']}, script {script}, "
          f"token {'embedded' if token else 'from Kaggle secret'})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=sorted(PROFILES), default="pilot")
    ap.add_argument("--script", default=None)
    ap.add_argument("--no-embed-token", action="store_true")
    ap.add_argument("--kernel", default=None, help="kernel slug override (run several jobs of one profile at once)")
    ap.add_argument("--dataset", action="append", default=None, help="extra Kaggle dataset to attach")
    ap.add_argument("pilot_args", nargs="*", help="extra args for the script, e.g. -- --n-dev 50")
    a = ap.parse_args()
    build(a.pilot_args, not a.no_embed_token, a.profile, a.script, a.kernel, a.dataset)
