# NHL forecasts during a detailed shot-feed outage

## Plan

The expanded trial keeps its original fallback. Compare two independent
alternatives for times when detailed shots are unavailable but verified
team data and possession events still arrive. Keep every other input
including player projections already present in the base forecast.
Remove shot style, the new goalie rotation model and the separate
opponent-adjusted quality correction. Train the remaining 12 weights on
previous seasons with the original constrained logistic pooling rule.
When all twelve agree use the nine-member timing adjustment since those
nine necessarily agree too. Test this directly and with half the
special-teams correction in log odds. No new data is required at game
time beyond the team and event records.

Use the existing nine-member fallback as the primary reference. Select
on 2018–21 requiring at least as many winners and improved Brier and log
loss, then rank by winners and log loss. Compare to 2022–24 and the
1,896 games starting in 2025 through December 20. Require improved
accuracy and probability scores over the fallback in both later periods
to justify a new private test. Report paired weekly intervals and full
14-member performance. This measures a simulated outage across all
games. It is not prospective evidence.

## Results through December 20

| Correct picks | 2018–21 / 4,533 | 2022–24 / 3,936 | Recent / 1,896 | Current / 584 |
|---|---:|---:|---:|---:|
| V4.1 | 2,726 | 2,396 | 1,089 | 355 |
| Nine | 2,733 | 2,386 | 1,102 | 359 |
| Twelve | 2,744 | 2,393 | 1,107 | 360 |
| Twelve plus special teams | 2,734 | 2,381 | 1,102 | 358 |
| Fourteen | 2,729 | 2,393 | 1,106 | 361 |
| Half adjustment | 2,722 | 2,388 | 1,111 | 360 |

The screen chose twelve. Against nine it gained 11, 7 and 5 winners.
The recent simultaneous 95% interval spans −0.59 to +1.11 percentage
points. Its recent log loss improved from 0.672290 to 0.672180 but its
check log loss rose from 0.656410 to 0.656527 and Brier rose from
0.232322 to 0.232380. The existing fallback stays in place.

Run scripts.nhl_reduced_inputs on the private V4 root and a new output
directory. The [December extension](nhl-december-replay.md) must have
its validated reconstruction cache in research/dec21/rebuild.
