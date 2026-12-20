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
