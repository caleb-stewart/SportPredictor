# Does the opponent or a relief appearance change which goalie starts?

## Plan before fitting

Extend the previous [starter projection](nhl-starter-projection.md)
with the opponent, subsequent relief usage within a prior game,
recent saves relative to expectations, days and shots faced since a
previous start, and a starter's own past results. The opponent signal
uses the current pregame V4.1 win probability from the team's perspective.
Use the same prior 20 games, learned conditional choice and anonymous
entry for a goalie outside the list. Only earlier dates may affect input
values. Use the first goalie facing an eligible shot for the training
label. Do not use future fixtures or the target lineup. Evaluate
identity against both the shot proxy and the existing official starter
archive on shared dates.

Estimate the expected goalie skill and most likely goalie's skill for
each club. Compare those two projections, their change from the original
expected projection, and their joint effect as corrections to V4.1.
Select on 2018–21, check 2022–24 and measure the 1,878 recent games through
December 18 separately and together as in the [shot strength study](nhl-latent-strength.md).
Estimate adjustments only from earlier seasons and keep all games.
Include original expected skills as control. Separately measure how often
early Home Lab starter reports were accurate against shot IDs. Use first
complete records at least ten minutes before scheduled start and freeze
IDs before comparing with outcomes. Do not substitute retrospective
labels for pregame information. Data include the NHL and
[MoneyPuck.com](https://moneypuck.com/data.htm) shot records.

## December 20 results

| Forecast | Screen / 4,533 | Check / 3,936 | Recent / 1,878 | 2026 / 566 |
|---|---:|---:|---:|---:|
| V4.1 | 2,726 | 2,396 | 1,077 | 343 |
| Original expected skill | 2,734 | 2,396 | 1,082 | 346 |
| Revised expected skill | 2,735 | 2,402 | 1,080 | 345 |
| Most likely starter | 2,733 | 2,397 | 1,073 | 341 |
| Change in expected skill | 2,732 | 2,393 | 1,078 | 342 |
| Both revised measures | 2,734 | 2,397 | 1,076 | 340 |

The revised ranker got 2,498 of 3,611 recent official starters correct,
up from 2,424. It also improved in the screen (6,249 versus 5,993) and
check (5,391 versus 5,232). Against first eligible shot IDs the new
ranker got 2,585 of 3,733 compared with 2,504. Only five games had
two early confirmed Home Lab starters. Those reports matched all ten
shot IDs, compared with eight for the revision and six for the original.

The initial selection, revised expected skill, improved winner count
over V4.1 by three recently. The simultaneous 95% weekly interval was
−0.55 to +0.87 percentage points, and log loss rose from 0.67438 to
0.67488. No promotion. Two runs of python -m scripts.nhl_goalie_assignments
with the private V4 root and new output directories gave identical
files. Retain the manifest research/availability/goalie-receipts.json
alongside the backed-up NHL lineups.
