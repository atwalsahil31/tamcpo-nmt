"""LLM track (methodology Step 3): Llama-3.1-8B-Instruct + 4-bit QLoRA SFT on ~20k BPCC En-Hi pairs.

Stages (comma-separated, run in order):
  data      clean BPCC (or IITB for smoke tests), drop test-set overlap, sample --n-train pairs
  base      evaluate the untuned model (zero-shot): FLORES devtest En->Hi + TAM contrastive accuracy
  sft       QLoRA SFT, saves the LoRA adapter to <out>/adapter
  eval_sft  evaluate the SFT model the same way

    python llm_track.py --out outputs --stages data,base,sft,eval_sft
    python llm_track.py --model Qwen/Qwen2.5-0.5B-Instruct --source iitb --n-train 500 --n-test 40   # smoke
"""
import argparse
import json
import os
import random
import re
import time
import unicodedata

import torch

from pilot import flores, in22, scores

# Ungated mirror of meta-llama/Llama-3.1-8B-Instruct; safetensors SHA-256 verified identical on 2026-11-06.
LLAMA = "unsloth/Meta-Llama-3.1-8B-Instruct"
BHASKAR_ENHI_CHRF = 51.21
TAM_PAIRS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tam_pairs_flores_dev.jsonl")
PROMPT = "Translate the following English text into Hindi. Reply with only the Hindi translation.\n\n{src}"


def log(*a):
    print(f"[llm {time.strftime('%H:%M:%S')}]", *a, flush=True)


# ---------------------------------------------------------------- data
def _norm(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()


def _script_ratio(s, lo, hi):
    letters = [c for c in s if c.isalpha()]
    return sum(lo <= ord(c) <= hi for c in letters) / max(1, len(letters))


def _latin_ratio(s):
    letters = [c for c in s if c.isalpha()]
    return sum(c.isascii() for c in letters) / max(1, len(letters))


def load_bpcc(subsets):
    from huggingface_hub import hf_hub_download
    pairs = []
    for sub in subsets:
        path = hf_hub_download("ai4bharat/BPCC", f"{sub}/hin_Deva.tsv", repo_type="dataset",
                               token=os.environ.get("HF_TOKEN"))
        import csv
        csv.field_size_limit(10 ** 7)
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))  # header: tgt, src, src_lang, tgt_lang (quoted fields)
        n0 = len(pairs)
        for r in rows:
            if r.get("src_lang") == "eng_Latn" and r.get("tgt_lang") == "hin_Deva":
                pairs.append((r["src"], r["tgt"]))
            elif r.get("src_lang") == "hin_Deva" and r.get("tgt_lang") == "eng_Latn":
                pairs.append((r["tgt"], r["src"]))
        log(f"BPCC {sub}: {len(rows)} rows, {len(pairs) - n0} En-Hi pairs; first: {pairs[n0] if len(pairs) > n0 else None}")
    return pairs


def load_iitb():
    from datasets import load_dataset
    ds = load_dataset("cfilt/iitb-english-hindi", split="train")
    return [(t["en"], t["hi"]) for t in ds["translation"]]


def clean_pool(a):
    """Cleaned, test-decontaminated, shuffled (seed) pool. Split used across the project:
    pool[:n_train] = SFT, pool[n_train:-5000] = preference-training sources, pool[-5000:] = TAM challenge set."""
    raw = load_bpcc(a.bpcc_subsets.split(",")) if a.source == "bpcc" else load_iitb()
    stats = {"source": a.source, "raw": len(raw)}
    held = set()
    for split in ("dev", "devtest"):
        held |= {_norm(x).lower() for x in flores(split, "eng_Latn") + flores(split, "hin_Deva")}
    for name in ("IN22-Gen", "IN22-Conv"):
        d = in22(name)
        if d:
            held |= {_norm(x).lower() for x in d[0] + d[1]}
    seen, keep, drop = set(), [], {"length": 0, "ratio": 0, "script": 0, "duplicate": 0, "test_overlap": 0}
    for en, hi in raw:
        en, hi = _norm(en), _norm(hi)
        ne, nh = len(en.split()), len(hi.split())
        if not (3 <= ne <= 80 and 3 <= nh <= 100):
            drop["length"] += 1
        elif not 0.5 <= nh / ne <= 2.5:
            drop["ratio"] += 1
        elif _latin_ratio(en) < 0.9 or _script_ratio(hi, 0x900, 0x97F) < 0.8:
            drop["script"] += 1
        elif en.lower() in held or hi.lower() in held:
            drop["test_overlap"] += 1
        elif en.lower() in seen:
            drop["duplicate"] += 1
        else:
            seen.add(en.lower())
            keep.append({"src": en, "tgt": hi})
    random.Random(a.seed).shuffle(keep)
    stats.update(dropped=drop, clean=len(keep))
    return keep, stats


def build_data(a):
    keep, stats = clean_pool(a)
    train = keep[:a.n_train]
    stats.update(train=len(train))
    with open(os.path.join(a.out, "sft_train.jsonl"), "w", encoding="utf-8") as f:
        for x in train:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "data_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    log("data:", json.dumps(stats))
    return train


# ---------------------------------------------------------------- model
def load_model(name, adapter=None, trainable=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(name, token=os.environ.get("HF_TOKEN"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.float16)  # T4 has no bf16
    model = AutoModelForCausalLM.from_pretrained(name, quantization_config=q, device_map={"": 0},
                                                 torch_dtype=torch.float16, token=os.environ.get("HF_TOKEN"))
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    return model, tok


def prompt_text(tok, src):
    return tok.apply_chat_template([{"role": "user", "content": PROMPT.format(src=src)}],
                                   tokenize=False, add_generation_prompt=True)


def stop_ids(tok):
    ids = {tok.eos_token_id}
    for t in ("<|eot_id|>", "<|im_end|>", "<|end_of_text|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tok.unk_token_id:
            ids.add(i)
    return sorted(i for i in ids if i is not None)


def encode_pair(tok, src, tgt, max_len, with_eos=True):
    """input_ids for prompt+target, with labels masked to the target tokens only."""
    p = tok(prompt_text(tok, src), add_special_tokens=False)["input_ids"]
    t = tok(tgt, add_special_tokens=False)["input_ids"] + ([stop_ids(tok)[0]] if with_eos else [])
    t = t[:max(1, max_len - len(p))]
    return {"input_ids": p + t, "labels": [-100] * len(p) + t}


def pad_batch(tok, feats, left=False):
    n = max(len(f["input_ids"]) for f in feats)
    out = {"input_ids": [], "attention_mask": [], "labels": []}
    for f in feats:
        k = n - len(f["input_ids"])
        pad = lambda xs, v: ([v] * k + xs) if left else (xs + [v] * k)
        out["input_ids"].append(pad(f["input_ids"], tok.pad_token_id))
        out["attention_mask"].append(pad([1] * len(f["input_ids"]), 0))
        out["labels"].append(pad(f.get("labels", [-100] * len(f["input_ids"])), -100))
    return {k: torch.tensor(v) for k, v in out.items()}


@torch.no_grad()
def translate(model, tok, srcs, bs):
    model.eval()
    tok.padding_side = "left"
    hyps = []
    for i in range(0, len(srcs), bs):
        enc = tok([prompt_text(tok, s) for s in srcs[i:i + bs]], add_special_tokens=False,
                  padding=True, return_tensors="pt").to(model.device)
        gen = model.generate(**enc, max_new_tokens=256, do_sample=False, num_beams=1,
                             eos_token_id=stop_ids(tok), pad_token_id=tok.pad_token_id, use_cache=True)
        for g in tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True):
            lines = [l.strip() for l in g.strip().split("\n") if l.strip()]
            hyps.append(lines[0] if lines else "")
        if i // bs % 10 == 0:
            log(f"translate {i + len(srcs[i:i + bs])}/{len(srcs)}")
    return hyps


@torch.no_grad()
def loglik(model, tok, srcs, tgts, bs=8):
    model.eval()
    out = []
    for i in range(0, len(srcs), bs):
        b = pad_batch(tok, [encode_pair(tok, s, t, 1024, with_eos=False) for s, t in zip(srcs[i:i + bs], tgts[i:i + bs])])
        b = {k: v.to(model.device) for k, v in b.items()}
        logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1].float()
        lab = b["labels"][:, 1:]
        mask = lab != -100
        lp = torch.log_softmax(logits, -1).gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1) * mask
        out += lp.sum(1).tolist()
    return out


def evaluate(model, tok, a, tag):
    """Base-model evaluation of a PeftModel runs with the adapter disabled."""
    import contextlib
    ctx = model.disable_adapter() if tag == "base" and hasattr(model, "disable_adapter") else contextlib.nullcontext()
    with ctx:
        return _evaluate(model, tok, a, tag)


def _evaluate(model, tok, a, tag):
    t0 = time.time()
    res = {}
    for i, path in enumerate(a.tam_pairs):
        pairs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        srcs = [p["src"] for p in pairs]
        pos, neg = loglik(model, tok, srcs, [p["pos"] for p in pairs]), loglik(model, tok, srcs, [p["neg"] for p in pairs])
        by = {}
        for p, ps, ns in zip(pairs, pos, neg):
            for k in ("all", p["rule"]) + (("en_verified",) if p.get("en_ok") else ()):
                c, n = by.get(k, (0, 0))
                by[k] = (c + (ps > ns), n + 1)
        key = "contrastive" if i == 0 else "contrastive_" + os.path.splitext(os.path.basename(path))[0]
        res[key] = {k: {"acc": round(c / n, 4), "n": n} for k, (c, n) in sorted(by.items())}
        log(tag, key, os.path.basename(path), json.dumps(res[key]))
    if a.contrastive_only:
        res["minutes"] = round((time.time() - t0) / 60, 1)
        with open(os.path.join(a.out, f"contrastive_{tag}.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        return res
    split = getattr(a, "flores_split", "devtest")  # preference-tuning runs select on FLORES dev
    en, hi = flores(split, "eng_Latn")[:a.n_test], flores(split, "hin_Deva")[:a.n_test]
    hyps = translate(model, tok, en, a.gen_bs)
    res[f"flores_{split}/en-hi"] = {**scores(hyps, hi), "bhaskar_chrf": BHASKAR_ENHI_CHRF}
    res["minutes"] = round((time.time() - t0) / 60, 1)
    log(tag, "flores:", json.dumps(res[f"flores_{split}/en-hi"]))
    with open(os.path.join(a.out, f"hyp_{tag}_flores_{split}_en-hi.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(hyps) + "\n")
    with open(os.path.join(a.out, f"eval_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res


# ---------------------------------------------------------------- SFT
def sft(model, tok, train, a):
    import gc
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments
    gc.collect()
    torch.cuda.empty_cache()
    # Not prepare_model_for_kbit_training: it upcasts embed_tokens and lm_head (128k vocab) to fp32,
    # +~2 GiB each, which OOMs a 16 GB T4. LoRA adapters are still kept in fp32 by peft.
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    feats = [encode_pair(tok, x["src"], x["tgt"], a.max_len) for x in train]
    tok.padding_side = "right"
    args = TrainingArguments(output_dir=os.path.join(a.out, "trainer"), per_device_train_batch_size=a.bs,
                             gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, num_train_epochs=a.epochs,
                             lr_scheduler_type="cosine", warmup_ratio=0.03, logging_steps=25, fp16=True,
                             optim="paged_adamw_8bit", save_strategy="no", report_to="none",
                             group_by_length=True, remove_unused_columns=False, seed=a.seed,
                             gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(feats)

        def __getitem__(self, i):
            return feats[i]

    trainer = Trainer(model=model, args=args, train_dataset=DS(), data_collator=lambda fs: pad_batch(tok, fs))
    t0 = time.time()
    out = trainer.train()
    model.save_pretrained(os.path.join(a.out, "adapter"))
    tok.save_pretrained(os.path.join(a.out, "adapter"))
    info = {"train_loss": round(out.training_loss, 4), "minutes": round((time.time() - t0) / 60, 1),
            "n_train": len(feats), "log": trainer.state.log_history}
    with open(os.path.join(a.out, "sft_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    log("sft done:", info["train_loss"], "loss,", info["minutes"], "min")
    model.config.use_cache = True
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--stages", default="data,base,sft,eval_sft")
    ap.add_argument("--model", default=LLAMA)
    ap.add_argument("--adapter", default=None,
                    help="existing LoRA adapter dir, or 'auto' to find adapter_config.json under /kaggle/input")
    ap.add_argument("--contrastive-only", action="store_true", help="evaluation stages skip FLORES translation")
    ap.add_argument("--tam-pairs", nargs="+", default=[TAM_PAIRS])
    ap.add_argument("--source", choices=["bpcc", "iitb"], default="bpcc")
    ap.add_argument("--bpcc-subsets", default="bpcc-seed-latest")
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-test", type=int, default=100000)
    ap.add_argument("--flores-split", default="devtest", help="FLORES split for evaluation (dev for tuning)")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--gen-bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    stages = a.stages.split(",")
    if a.adapter == "auto":
        import glob
        hits = glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
        if not hits:
            raise SystemExit("--adapter auto: no adapter_config.json under /kaggle/input")
        a.adapter = os.path.dirname(hits[0])
        log("adapter:", a.adapter)
    log("args:", vars(a))

    train = build_data(a) if "data" in stages else None
    if not {"base", "sft", "eval_sft"} & set(stages):
        return
    model, tok = load_model(a.model, a.adapter)
    summary = {"model": a.model}
    prev = os.path.join(a.out, "eval_base.json")
    if "base" not in stages and os.path.exists(prev):
        summary["base"] = json.load(open(prev, encoding="utf-8"))
    if "base" in stages:
        summary["base"] = evaluate(model, tok, a, "base")
    if "sft" in stages:
        if train is None:
            train = [json.loads(l) for l in open(os.path.join(a.out, "sft_train.jsonl"), encoding="utf-8")]
        model = sft(model, tok, train, a)
    if "eval_sft" in stages:
        summary["sft"] = evaluate(model, tok, a, "sft")

    if a.contrastive_only:
        return
    lines = [f"# LLM track: {a.model}", "", "| system | FLORES devtest En->Hi chrF | chrF++ | BLEU | TAM contrastive (en_verified) | TAM contrastive (all) |",
             "|---|---|---|---|---|---|"]
    for k in ("base", "sft"):
        if k in summary:
            r, c = summary[k]["flores_devtest/en-hi"], summary[k]["contrastive"]
            lines.append(f"| {k} | {r.get('chrf')} | {r['chrf++']} | {r['bleu']} | {c.get('en_verified', {}).get('acc')} | {c['all']['acc']} |")
    lines += ["", f"Target (Bhaskar et al., En->Hi FLORES chrF): {BHASKAR_ENHI_CHRF}"]
    with open(os.path.join(a.out, "llm_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
