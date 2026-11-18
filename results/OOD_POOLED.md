# OOD gen-TAM with 3 TAM-CPO seeds and NTREX-128 (revision task B3)

Items: 1028 (flores_devtest 140, in22_gen 162, in22_conv 164, ntrex 562). Accuracy over parsed outputs; p = exact McNemar vs SFT on all pooled items (unparsed = wrong).

| System | flores_devtest | in22_gen | in22_conv | ntrex | pooled | p |
|---|---|---|---|---|---|---|
| it2 | 97.0 | 92.8 | 92.2 | 95.3 | 94.6 | 0.0 (53 vs 115) |
| base | 88.6 | 90.5 | 83.7 | 81.2 | 84.1 | 0.0 (121 vs 64) |
| sft | 93.2 | 92.8 | 82.9 | 87.8 | 88.5 | - |
| s42 | 95.5 | 94.2 | 86.0 | 90.2 | 90.9 | 0.0226 (22 vs 41) |
| s43 | 96.2 | 94.2 | 85.3 | 90.1 | 90.8 | 0.0817 (25 vs 40) |
| s44 | 96.2 | 94.1 | 84.1 | 89.8 | 90.4 | 0.1196 (28 vs 42) |
| seqcpo | 94.7 | 95.5 | 86.6 | 90.9 | 91.5 | 0.008 (29 vs 54) |
| bal | 96.2 | 94.7 | 85.4 | 91.1 | 91.4 | 0.0141 (26 vs 48) |

Majority vote of 3 seeds vs SFT: acc_all 84.7, McNemar 24 vs 40, p = 0.0599.
Mean over seeds minus SFT (acc_all): 1.56 pp, 95% CI [0.13, 3.02], paired bootstrap p = 0.0342.
