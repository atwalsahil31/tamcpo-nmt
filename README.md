# TAM-CPO: TAM-Targeted Preference Optimization for LLM-Based English-to-Hindi MT

[![checks](https://github.com/atwalsahil31/tamcpo-nmt/actions/workflows/checks.yml/badge.svg)](https://github.com/atwalsahil31/tamcpo-nmt/actions/workflows/checks.yml)

Code and data for the paper *TAM-Targeted Preference Optimization for LLM-Based English-to-Hindi Machine
Translation* (Sahil Atwal, Hari Singh, Aman Sharma; JUIT Waknaghat).

LLM translators often get Hindi tense, aspect and mood (TAM) wrong, and surface metrics hardly notice. TAM-CPO
builds rule-based, source-inconsistent TAM negatives from Hindi reference translations and uses them in
contrastive preference optimization of a Llama-3.1-8B translator. Generation-based TAM accuracy rises from 88.2%
to 90.8% of all in-domain items (three seeds, each p < 0.001); chrF++ is unchanged and neural metrics improve
slightly.

## Contents

| Path | What it is |
|---|---|
| `src/tam.py` | Hindi TAM classifier and the five rewrite rules (Stanza UD parse) |
| `src/tam_negatives.py`, `src/audit_pairs.py` | Build TAM preference pairs from BPCC; audit them for known rule bugs |
| `src/quality_pairs.py`, `src/qe_rescore.py` | CometKiwi- or MetricX-QE-ranked quality pairs from k=8 SFT samples |
| `src/llm_track.py` | QLoRA SFT and evaluation of Llama-3.1-8B / Qwen2.5-7B |
| `src/pref_train.py`, `src/multi_eval.py` | TAM-CPO and baseline preference training (CPO, unlikelihood), evaluation |
| `src/gen_tam_eval.py`, `src/mcnemar_gen.py` | Generation-based TAM accuracy and exact McNemar tests |
| `src/final_numbers.py`, `src/ood_pooled.py` | All gen-TAM numbers reported in the paper (all-item accuracy) |
| `src/metrics.py` | chrF/chrF++/BLEU, COMET-22, CometKiwi, MetricX-24 (+QE) with paired bootstrap |
| `src/validate_tagger.py` | Scorer validation against UD Hindi-HDTB gold |
| `src/llm_judge.py`, `src/gram_judge.py` | Qwen2.5-32B LLM judge for TAM labels and for grammaticality of negatives |
| `src/make_kaggle.py` | Packs a script into a Kaggle kernel (all experiments ran on Kaggle T4 GPUs) |
| `data/pairs/` | TAM pairs: training pool, held-out challenge set, FLORES dev, OOD sets |
| `data/hindi_tam_challenge/` | The Hindi TAM challenge set (1,003 English-verified items: 852 held-out + 151 FLORES dev) |
| `data/quality/` | The 3,378 CometKiwi-ranked quality pairs |
| `results/` | Final numbers, metrics, OOD analysis, scorer and judge validation |
| `paper/` | LaTeX source of the paper |
| `tests/check_data.py` | Data consistency checks (schema, counts vs. `stats.json`), run in CI on every push |

Each pair is a JSON line with `src` (English), `pos` (correct Hindi reference), `neg` (TAM-changed Hindi), `rule`
(TAM category), `en_tam` (English TAM) and `en_ok` (English TAM agrees with the rule; only `en_ok` pairs are used).
`tam_pairs_train_agr.jsonl` is the training pool regenerated after fixing the ergative-agreement rule found by the
grammaticality check (see the paper, Section V-E); `tam_pairs_train.jsonl` is the pool used for the main runs.

## Reproducing

1. `pip install -r requirements.txt`; download the Stanza Hindi model and spaCy `en_core_web_sm`.
2. Build pairs: `python src/tam_negatives.py --sets train,challenge,flores_dev` (CPU).
3. SFT: `python src/llm_track.py --stages data,base,sft,eval_sft` (one 16 GB GPU, 4-bit QLoRA).
4. Preference training: `python src/pref_train.py --quality data/quality/quality_pairs.jsonl --tam data/pairs/tam_pairs_train.jsonl --loss tam_cpo --eval dev,devtest,gen`.
5. Numbers: `python src/final_numbers.py` and `python src/metrics.py`.

To check the released data without a GPU or any dependencies: `python tests/check_data.py`.

Hugging Face access to the base models is read from the `HF_TOKEN` environment variable; no tokens are stored here.

## Licenses

- **Code** (`src/`): MIT, see `LICENSE`.
- **Data** (`data/`, `results/`): CC BY-SA 4.0, see `LICENSE-DATA`. The data contain sentences from FLORES-200
  (CC BY-SA 4.0), BPCC (CC0 / CC BY 4.0), IN22 (CC BY 4.0) and NTREX-128; please also respect their terms.
- Trained adapters are not included. Adapters derived from Llama 3.1 fall under the Llama 3.1 Community License.

## Citation

Citation details will be added on publication.
