# Chance creation versus finishing in NHL matchups

## Plan before running

The existing linked model estimates goals, shots and wins. Instead
estimate how many expected goals a club creates against an opponent,
and separately how many goals above shot expectation its skaters and
opposing team goaltending contribute. These estimates represent team
effects, with no assumption about who will start. Use [MoneyPuck.com](https://moneypuck.com/data.htm)
raw shots and the existing [shot audit](nhl-shot-context.md) with
season-forward shot probabilities. Exclude overtime and empty nets from
strength updates. Retain every winner, including shootouts, for grading.

For each date update two attack and defense models jointly across
clubs after predicting all matchups. For chances use variance one
and initial state variance 0.09. For goals above expectation use shot
variance summed per side, floored at one, and initial state variance
0.04. Halve means across summers. Initialize league home and away
chance rates at 2.8 and 2.6 with 100 prior games each and update within
season. Test a slow and fast drift with per-appearance variances
0.0004 and 0.0025. Compare offsets from chances, finishing, both speeds
and uncertainty, and a separate logistic classifier using matchup
estimates and rest. Use the existing V4.1 fallback on missing history
(fewer than five prior boxes for a club) and the first training period.

Fit through the previous season only. Follow the same 2018–21 selection
and 2022–24 check as the venue study. Count all correct winners across
2025–26 and 2026–27 through December 18, individually and combined.
Report weekly paired intervals and corrections to consensus mistakes.

## December 20 results

The first year trained shot probabilities. A further 12,716 valid game
boxes updated the strength filters. Five recent games retained V4.1.

| Model | Screen / 4,533 | Check / 3,936 | Recent / 1,878 | Partial / 566 | Shared misses fixed / correct lost |
|---|---:|---:|---:|---:|---:|
| V4.1 | 2,726 | 2,396 | 1,077 | 343 | 0 / 0 |
| Chance quality | 2,734 | 2,385 | 1,083 | 346 | 0 / 1 |
| Finishing | 2,726 | 2,395 | 1,077 | 345 | 3 / 8 |
| Slow | 2,725 | 2,388 | 1,081 | 349 | 3 / 5 |
| Fast | 2,710 | 2,383 | 1,078 | 346 | 2 / 6 |
| Both speeds | 2,724 | 2,389 | 1,074 | 347 | 2 / 7 |
| Standalone | 2,709 | 2,378 | 1,063 | 341 | 61 / 58 |

The selected chance quality correction improved log loss in each period,
but lost 11 correct decisions in the check and gained six recently.
The simultaneous weekly 95% interval on its recent accuracy gain is
−1.21 to +1.85 percentage points. The independent classifier corrected
61 shared misses while introducing 58 new ones on consensus games.
No promotion. Reproduce with python -m scripts.nhl_latent_strength
using the V4 root and a fresh output folder after the December extension.
