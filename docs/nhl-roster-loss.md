# Missing regulars and returns

## Plan before measuring winners

Use three seasons of [NHL contracts](https://github.com/ehlersio/nhl-contracts), the [player box archive](https://huggingface.co/datasets/jjerlee/nhl-analytics) and V4.1 (including [MoneyPuck.com](https://moneypuck.com/data.htm)). The open injured reserve table's 1,109 current season entries refer to just 34 identified players. Do not count them as separate injuries or interpret a missing skater as injured. A player can miss games because of injury, trades, healthy scratches or other reasons.

For each team use the previous 12 validated games of the current season as a reference. For each skater in at least six, compare appearance frequency to a projection from the preceding one or three games. A positive difference indicates a possible return. Weight the change in appearances by the annual value above one million dollars, capped at nine million, with unknowns at three million as in the contract study. Also try a count-only adjustment, a high-value group limited to reported amounts of at least six million, and a simple fit on the changes and counts. All contract signals require publication and signing on or before the date two days before the target.

Apply 0.015 log odds per million for value changes and 0.04 per regular for counts. Compare home minus away. Require 12 preceding valid games for both clubs, keeping V4.1 whenever unavailable. Use 2024–25 for screening fixed formulas, previous seasons only from 2024 for the logistic fit, the same selection rule and full-schedule evaluation as the contract study. Separately check the ability to predict absences against real observations from the existing Home Lab lineup worker, with no game outcomes used for the absence audit. Keep actual lineups and final box identities out of every game forecast.

## Results on December 20

The live lineup audit matched 935 regular-player observations against 12 earlier archived boxes per team. The first accepted pregame roster omitted 114 of those regulars. Always expecting them to dress would miss 114. Using their latest appearance alone missed 65, while majority participation in the last three missed 86. These repeated observations are correlated. The audit measures lineup availability only. The output includes hashes of each source record. New lineup observations can change the audit independently of the frozen winner replay.

| Model | 2024–25 / 1,312 | Recent / 1,847 | Recent log loss |
|---|---:|---:|---:|
| V4.1 | 790 | 1,060 | 0.673907 |
| Last lineup value | 797 | 1,056 | 0.675045 |
| Three-game value | 801 | 1,066 | 0.674834 |
| Count only | 793 | 1,055 | 0.674232 |
| High-value regulars | 797 | 1,059 | 0.674513 |
| Learned | V4.1 fallback | 1,059 | 0.674383 |

The screen retained V4.1. Three-game value added four winners in 2025–26 and two in the partial current season. The simultaneous weekly 95% interval for the change was −0.83 to +1.48 percentage points. The gain in winners came with worse pooled probability quality. A total of 400 recent games used fallback probabilities. Reproduce with python -m scripts.nhl_roster_loss, the private V4 root and a fresh destination.
