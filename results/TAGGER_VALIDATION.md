# Gen-TAM scorer validation vs. UD Hindi-HDTB gold (2026-11-12)

Gold TAM per sentence derived from HDTB's linguist-annotated features (Aspect/Tense/Mood/VerbForm of root + aux;
progressive = bare stem + रहना Aspect=Perf), independent of tam.py rules. `validate_tagger.py`, kernel `tam-tagger-val`
(UD r2.14, dev+test = 3343 sentences, 2140 in the 5 eval classes). Results: results_tam-tagger-val/outputs/.

| condition | dev | **test** (held out from Stanza training) |
|---|---|---|
| rules on gold trees (dev+test) | 95.3 | |
| Stanza pipeline (as used in eval) | 95.5 | **94.2** |

Test split, Stanza pipeline, per class (recall / precision): perf 95.7 / 91.6 (n=627), pres_perf 91.1 / 93.2 (n=270),
prog 98.7 / 85.1 (n=75), fut 90.7 / 98.9 (n=97). imp not testable (1 gold imperative in HDTB news text).
Known rule limitation: continuatives ("बोलता रहा") are tagged prog -> prog precision ~85-88%.
Caveat: validates the scorer on human-written Hindi, not on MT output.
