# NHL pair continuity

## Protocol before scoring

Use actual five-on-five combinations from the [shift study](nhl-shift-impact.md)
to estimate how previous lineup changes affect the next result. Each
shot contributes ten distinct pairs per side. Within each game normalize
exposure by the number of shots. This measures share of shot involvement
and does not assume constant activity per minute.

Project the next game from the previous three eligible games. Measure
how much that projection differs from the preceding ten games and
measure pair concentration and previous playing experience. Count pair
history across trades, weight with a 180-day half-life and shrink towards
zero with 150 attempts. Compare projected shot, chance and goal shares
above the team mean of the corresponding games. This last comparison
controls for team performance but can still reflect individual skill.

Test continuity, pair performance, the difference in pair performance
between projected and previous lineups, and the combined features.
Require five earlier eligible games per team per season. Retain prior
forecasts elsewhere. Fit log-odds offsets on earlier seasons only.
Select separately against V4.1 and the expanded half-adjustment using
the same screen, periods, metrics and uncertainty calculations as the
shift study. No changes to live predictions based on this evaluation.

## Results

Across 84,348 distinct pairs, both historical screens kept their starting
forecast. The player pair variables changed 1,695 eligible forecasts or
left their probability at baseline. Each comparison scored all 1,878
recent games.

| Correct picks | V4.1 screen | V4.1 check | V4.1 recent | Expanded screen | Expanded check | Expanded recent |
|---|---:|---:|---:|---:|---:|---:|
| Starting model | 2,726 | 2,396 | 1,077 | 2,722 | 2,388 | 1,099 |
| Continuity | 2,712 | 2,404 | 1,073 | 2,710 | 2,388 | 1,086 |
| Pair performance | 2,743 | 2,394 | 1,069 | 2,744 | 2,384 | 1,087 |
| Changes | 2,723 | 2,390 | 1,076 | 2,736 | 2,381 | 1,096 |
| Combined | 2,719 | 2,396 | 1,076 | 2,719 | 2,378 | 1,078 |

Pair performance lowered recent log loss for both methods, from 0.674375
to 0.673825 and from 0.672901 to 0.672534 respectively. It cost eight
and twelve winners. None qualifies for promotion. Reproduce with
scripts.nhl_pair_continuity using the immutable matched shots.
