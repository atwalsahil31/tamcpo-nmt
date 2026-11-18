# Hindi TAM Challenge Set (English→Hindi)

Contrastive pairs for testing whether English→Hindi MT systems get Hindi **tense–aspect–mood (TAM)** right.
Each item is an English source, a correct Hindi translation (`pos`) and a minimally edited version of it (`neg`)
whose main-clause verb group has the wrong TAM. Everything else in `neg` is the same as in `pos`.

| File | Source | Pairs | English-verified |
|---|---|---|---|
| `challenge.jsonl` | held-out BPCC (bpcc-seed-latest, last 5,000 of the cleaned pool, never used for training) | 1,148 | 852 |
| `flores_dev.jsonl` | FLORES-200 dev | 238 | 151 |

Per-rule counts are in `stats.json`.

## Fields

- `src`: English source sentence
- `pos`: reference Hindi translation (correct TAM)
- `neg`: the same translation with one rule-based TAM edit
- `rule`: the TAM category of `pos` that the edit breaks:

| rule | correct (`pos`) | negative (`neg`) |
|---|---|---|
| `prog` (progressive → habitual) | जा रहा था | जाता था |
| `perf` (perfective → habitual) | गया | जाता था |
| `pres_perf` (present perfect → past perfect) | खा लिया है | खाया था |
| `fut` (future → present) | आएगा | आता है |
| `imp` (imperative → indicative) | जाओ | जाता है |

- `en_tam`: TAM of the English main verb, tagged with spaCy
- `en_ok`: `true` when the English TAM agrees with the Hindi reference's TAM. **Use the `en_ok` subset for headline
  numbers**: on the other items the reference itself may have shifted tense relative to the English.

## Two ways to evaluate

1. **Contrastive accuracy**: the share of pairs where the model scores `log P(pos | src) > log P(neg | src)`.
   Strong systems are close to the ceiling here (IndicTrans2-1B: 99.4%; Llama-3.1-8B SFT: 99.7% on the en-verified
   challenge items), so this test mainly finds weak systems.
2. **Generation-based TAM accuracy** (recommended): translate `src` freely, parse the output with Stanza, and check
   whether the main-clause TAM matches `rule` (`gen_tam_eval.py` in the project code). This is the test that
   separates systems: IndicTrans2 96.8%, Llama-3.1-8B zero-shot 87.9%, SFT 92.5% (accuracy on parsed outputs).

## How it was built

Rule-based negatives (`tam.py`, `tam_negatives.py`) are applied to Stanza-parsed Hindi references. Pairs were
checked for known rule bugs with `audit_pairs.py`, and 25 flagged system outputs were reviewed by hand. Known
limitations: the progressive and imperative categories are small (47 and 6 en-verified items across both files),
and the TAM labels come from rules plus a parser, not from human annotation.

## Licence

The source texts come from BPCC (CC-BY-4.0, AI4Bharat) and FLORES-200 (CC-BY-SA-4.0). The derived pairs are released
under CC-BY-SA-4.0 with attribution to both sources.
