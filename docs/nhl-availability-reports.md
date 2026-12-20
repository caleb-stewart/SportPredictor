# Pregame NHL player availability

## Plan before grading

Use the [PlayerWON NHL player availability dataset](https://www.playerwon.ca/data/nhl/availability/),
accessed December 20, 2026, all seasons, live captures only. This private
download has records for 2026–27. It retains the latest observation
per team and game. It does not establish what our website displayed.
Use only the reported category, IDs, capture times and quality flags,
without the health details or player names. Require both teams on the
correct date with explicit pregame eligibility, no review flags and
capture at least ten minutes before scheduled start. Require at least
17 projected skaters or goalies with resolved IDs on each side and no
duplicate or contradictory resolved players. Never substitute postgame
rosters or historical reconstructions. Retain baseline probabilities
for every uncovered game. Audit earlier game participation separately
using the [player boxes](https://huggingface.co/datasets/jjerlee/nhl-analytics)
and [MoneyPuck.com](https://moneypuck.com/data.htm).

For each regular skater appearing in at least six of the prior twelve
available team games, compare reported availability with prior appearance
frequency. Use only explicit labels. Unmentioned players get zero change.
As in the earlier [roster study](nhl-roster-loss.md), value a player at
the latest dated contract amount above one million dollars capped at nine,
using three million total when unavailable. Apply 0.015 log odds per
million of net change and compare with 0.04 per skater, a stars-only
adjustment (six million or more), and an incremental adjustment relative
to the last three games. Require 12 prior games this season on both
sides. Use the same fixed adjustments on V4.1 and on the frozen 14-model
reference. Compare forecast availability to actual dressed skater boxes
only after preparing forecasts. Measure the latest-game proxy on the
same observations. Give full-schedule results through December 18 for
2026–27 and for both recent seasons together with paired uncertainty.
Report coverage and mistakes corrected and introduced on consensus
decisions. These are exploratory replays with no automatic promotion.

## Findings on December 20

Of 422 games, three were beyond the December 18 evaluation cutoff.
303 reports inside the evaluation period arrived less than a minute
before scheduled start, and 14 more had review flags. Of the 102 that
passed, 84 had the required 12-game histories. Among 3,038 matched
regular skater observations, 346 missed the game. Reports missed 107
participation decisions versus 209 for the last game and 273 for the
last three. Observations for the same players and teams are correlated.

| Correction | V4.1 current / 566 | Fourteen current / 566 | Fourteen recent / 1,878 | Shared mistakes fixed / correct lost on fourteen |
|---|---:|---:|---:|---:|
| None | 343 | 348 | 1,093 | 0 / 0 |
| Value | 342 | 348 | 1,093 | 2 / 1 |
| Count | 340 | 348 | 1,093 | 0 / 1 |
| Stars | 340 | 346 | 1,091 | 2 / 1 |
| Incremental | 343 | 349 | 1,094 | 1 / 1 |

The extra correct pick for the incremental method came with a
simultaneous weekly 95% interval of −0.71 to +1.07 percentage points on
the full current season. Brier on the 84 eligible games rose from
0.20613 to 0.20626. No promotion. Run python -m
scripts.nhl_availability_reports with the private V4 root and an unused
destination. The archived source is research/availability/live.csv.gz.
Verify the hash before analysis. The public export can change over time.
