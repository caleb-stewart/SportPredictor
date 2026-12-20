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
