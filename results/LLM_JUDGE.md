# LLM judge as second TAM rater (2026-11-13)

Judge: Qwen2.5-32B-Instruct-AWQ (vLLM, greedy, 2xT4; kernel `saatwal/tam-llm-judge`, `llm_judge.py`).
Blind to system and gold label; sees English source + Hindi output, quotes the main-clause verb group, labels its TAM.
Few-shot examples are invented sentences (no test-set overlap). Results: `results_tam-llm-judge/outputs/judge_report.json`.

## 1. Judge vs human gold (UD Hindi-HDTB test, 5 eval classes, n=1070)
Judge 95.4% (Stanza scorer on the same items: 94.2%). Recall: perf 96.7, pres_perf 92.6, prog 93.3, fut 96.9, imp 100.

## 2. Judge vs Stanza scorer on MT outputs (it2/base/sft/po, n=5876)
Same label 90.1% (kappa 0.83); same correct/incorrect verdict 91.2% (kappa 0.54, low because ~90% of items are correct).
Most disagreements are outputs the scorer leaves unparsed (multi/other) or mis-tags (जीतकर ... किए -> imp), which the judge reads correctly.

## 3. Gen-TAM accuracy re-scored by the judge (unparsed = wrong; p = exact McNemar vs SFT)

| System | In-domain judge | (scorer) | p judge | OOD judge | (scorer) | p judge |
|---|---|---|---|---|---|---|
| Hindi reference | 96.5 | 99.9 | – | 93.1 | 99.4 | – |
| IndicTrans2 | 94.5 | 93.0 | 0.004 | 90.6 | 88.6 | 0.31 |
| Llama zero-shot | 87.8 | 82.7 | 0.0001 | 85.8 | 81.3 | 0.065 |
| Llama SFT | 91.8 | 88.2 | – | 88.8 | 85.0 | – |
| **PO (tam_cpo s42)** | **93.5** | 91.0 | **0.008** (27 vs 10) | **90.8** | 87.1 | 0.078 (15 vs 6) |

(Scorer column here counts unparsed as wrong, so it is lower than the acc_parsed numbers in RESULTS.md.)

## Takeaways
- The independent judge reproduces the ranking base < SFT < PO <= IT2 and the in-domain PO > SFT gain (+1.7, p=0.008).
  The circular-evaluation concern does not explain the result.
- OOD: same direction (+2.0) and same borderline significance as with the scorer (p=0.078 vs 0.064).
- Judge on the Hindi *references* is 96.5 / 93.1, so its own error rate is ~3.5-7%; main known weakness: past progressive
  (कर रहा था) labelled past_perfect (10 of 102 reference prog items). This lowers judge prog accuracy for every system alike.
- prog stays the weakest category for Llama under both raters (PO in-domain judge 68.1 vs IT2 83.0).
