# Can home and road special teams help predict winners?

[Riccardi, Campbell and Paul (2026)](https://doi.org/10.3384/ecp221007)
report a larger home offensive edge on power plays. That observation
motivates a pregame test of earlier team performance at each venue.

## Plan before measuring winners

Use verified [MoneyPuck.com](https://moneypuck.com/data.htm) team games,
the [December extension](nhl-forward-extension.md) and the existing
V4.1 reference. Compute team-specific 5-on-4 scoring and 4-on-5
prevention, including expected goals, actual goals and ice time.
Keep separate home and road histories, shrunk toward the team's overall
history. Compare corrections using all venues, venue differences alone,
matchup projections for the two power plays, an even-strength control,
and all features together. Use a 30-appearance half-life, half-weight
between seasons and ten prior games of shrinkage. Snapshot all features
before ingesting results for a date. Require five previous complete
games per side, leaving V4.1 on other games.

Fit regularized offsets only on prior seasons, select on 2018–21 by
most correct then lowest log loss with no fewer correct and better Brier
and log loss than V4.1. Check 2022–24 and report recent 2025–26 season
starts together and separately through December 18. Include all winners,
paired weekly intervals, and changes on 14-model consensus mistakes.
This is exploratory. No result on these repeatedly examined games
justifies a production switch.
