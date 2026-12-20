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

## Findings

14,055 of 14,078 team-game pairs passed the box checks. Five recent
games retained V4.1 because the clubs lacked prior observations.
Among 1,878 games, all 14 inputs agreed on 1,565 and missed 655 together.

| Adjustment | Screen / 4,533 | Check / 3,936 | Recent / 1,878 | 2026 / 566 | Recent unanimous fixed / lost |
|---|---:|---:|---:|---:|---:|
| V4.1 | 2,726 | 2,396 | 1,077 | 343 | 0 / 0 |
| All venues | 2,730 | 2,387 | 1,067 | 340 | 10 / 9 |
| Home and road differences | 2,733 | 2,397 | 1,073 | 344 | 0 / 0 |
| Power-play matchup | 2,722 | 2,395 | 1,080 | 345 | 1 / 0 |
| Even strength | 2,710 | 2,389 | 1,079 | 339 | 0 / 0 |
| Combined | 2,720 | 2,375 | 1,070 | 340 | 8 / 7 |

The initial selection was all venues. It lost nine in the check and
ten recently, with a simultaneous weekly 95% interval of −1.84 to +0.77
percentage points. The matchup gained three recently with worse log
loss (0.67481 versus 0.67438). Keep V4.1. Reproduce using
python -m scripts.nhl_home_special_teams with the V4 root and a new
destination, after generating research/extension-result-01.
