# v0.3a: early-failure monitor on R4

## Integrity

- scene3: 8 files, v0.2 code hashes, seed 202612234, freeze commit(s) 3d7dcc2
- scene4: 8 files, v0.2 code hashes, seed 202612234, freeze commit(s) 3d7dcc2
- livingroom2: 8 files, v0.2 code hashes, seed 202612234, freeze commit(s) 3d7dcc2

## Primary H1: motion + transmission statistics (M_GS) vs imposed backlash

Share of failures caught when flagging 20% of episodes at step 200.

| Task | Episodes | Success | Monitor (M_GS) | Imposed backlash (M_B) | Difference | 95% CI | CI low > 0 |
|---|---|---|---|---|---|---|---|
| scene3 | 716 | 0.66 | 0.336 | 0.301 | +0.035 | [-0.003, +0.075] | no |
| scene4 | 711 | 0.80 | 0.806 | 0.539 | +0.267 | [+0.193, +0.340] | yes |
| livingroom2 | 711 | 0.80 | 0.725 | 0.554 | +0.171 | [+0.104, +0.239] | yes |

Decision rule (CI low > 0 in at least 2 of 3 tasks): 2 of 3 -> **SUPPORTED**

## Primary H2: motion statistics only, what any robot logs (M_G), vs imposed backlash

Share of failures caught when flagging 20% of episodes at step 200.

| Task | Episodes | Success | Monitor (M_G) | Imposed backlash (M_B) | Difference | 95% CI | CI low > 0 |
|---|---|---|---|---|---|---|---|
| scene3 | 716 | 0.66 | 0.328 | 0.301 | +0.027 | [-0.018, +0.062] | no |
| scene4 | 711 | 0.80 | 0.806 | 0.539 | +0.267 | [+0.192, +0.342] | yes |
| livingroom2 | 711 | 0.80 | 0.711 | 0.554 | +0.157 | [+0.082, +0.231] | yes |

Decision rule (CI low > 0 in at least 2 of 3 tasks): 2 of 3 -> **SUPPORTED**

Random flagging catches 0.20 in expectation. Ties under M_B (one risk per level) are split in equal part.

## Secondary (no decision rule)

| Monitor | Task | Δ vs M_B at 10% | Δ vs M_B at 30% | Within-level AUROC | Frozen threshold: flag rate, recall | Success unflagged: monitor / M_B |
|---|---|---|---|---|---|---|
| M_GS | scene3 | +0.054 [+0.021, +0.089] | +0.029 [-0.005, +0.076] | 0.638 | 0.21, 0.340 | 0.717 / 0.702 |
| M_G | scene3 | +0.034 [+0.007, +0.075] | +0.016 [-0.029, +0.065] | 0.606 | 0.20, 0.332 | 0.714 / 0.702 |
| M_GS | scene4 | +0.204 [+0.141, +0.285] | +0.113 [+0.050, +0.178] | 0.843 | 0.19, 0.806 | 0.953 / 0.887 |
| M_G | scene4 | +0.204 [+0.141, +0.285] | +0.113 [+0.054, +0.181] | 0.837 | 0.19, 0.806 | 0.953 / 0.887 |
| M_GS | livingroom2 | +0.172 [+0.120, +0.237] | +0.133 [+0.070, +0.188] | 0.735 | 0.18, 0.711 | 0.931 / 0.889 |
| M_G | livingroom2 | +0.165 [+0.119, +0.230] | +0.077 [+0.012, +0.159] | 0.772 | 0.19, 0.704 | 0.928 / 0.889 |

| Task | AUROC M_GS / M_G / M_B / M_all / M_D | Recall at 20%: M_all / M_D (displacement only) |
|---|---|---|
| scene3 | 0.723 / 0.703 / 0.674 / 0.718 / 0.682 | 0.344 / 0.287 |
| scene4 | 0.927 / 0.930 / 0.833 / 0.925 / 0.836 | 0.806 / 0.561 |
| livingroom2 | 0.911 / 0.902 / 0.815 / 0.905 / 0.789 | 0.739 / 0.479 |
