# Does a higher projected penalty count increase the home advantage?

## Plan

[Riccardi, Campbell and Paul](https://www.ecp.ep.liu.se/index.php/linhac/article/view/1648)
reported a larger home offensive advantage during power plays.
The [previous venue study](nhl-home-special-teams.md) relied on ice time
and the [penalty model](nhl-penalty-ratings.md) relied on differences in
projected penalties. Here use the sum of the two pregame estimates.
Do more anticipated calls increase the value of home ice? Do they
favor the stronger special teams, or the underdog?

Recover baseline projections for both directions from prior regulation
noncoincident minors. Use the existing Poisson schedule adjustment.
Update [MoneyPuck.com](https://moneypuck.com/data.htm) five-on-four
quality and scoring rates for both attacking and defending teams with
a 30-game half-life, half carry and a prior of 30 two-minute exposures
at 0.20 goals per exposure. Use the mean of attack and opposing defense.
No current-game boxes or penalties enter pregame features.

Test the total forecast count and type totals centered on the historical
league mean, their interaction with special-team quality and finishing
advantages, an interaction with the favorite's log odds, and the joint
correction including expected goals per side weighted by opportunities.
Test independently on V4.1, twelve, fourteen and half. Keep existing
probabilities until both teams have five verified games. Fit only on
earlier seasons. Use the home calibration screen, periods and paired
weekly intervals across all 16 alternatives. All comparisons exploratory.

## December 21 results

There were 14,095 matched penalty summaries, 14,064 matched team boxes
and 13,998 games with enough history among 14,096 fixtures. All games
remain in the replay. Missing observations do not update that rating.

| Start | Recent original | Volume | Advantage | Favorite | Combined | Current combined |
|---|---:|---:|---:|---:|---:|---:|
| V4.1 | 1,089 | 1,091 | 1,088 | 1,089 | 1,086 | 356 |
| Twelve | 1,107 | 1,110 | 1,100 | 1,107 | 1,114 | 367 |
| Fourteen | 1,106 | 1,106 | 1,101 | 1,106 | 1,112 | 366 |
| Half adjustment | 1,111 | 1,105 | 1,101 | 1,111 | 1,107 | 358 |

The screen retained all original forecasts except V4.1, where it chose
advantage. That lost one winner in each subsequent comparison.

The twelve-input combined alternative reached 367/584 (62.84%) this
season through December 20. Relative to twelve it fixed 14 close calls
and missed seven more. The simultaneous 95% interval for overall change
was −0.84 to +3.23 percentage points. Its 2025–26 count did not change.
It reached 1,114/1,896 (58.76%) over both starts, with log loss 0.671979
versus 0.672180. The same change lost 26 winners on the screen and 12
on the check and worsened log loss on both. Treat the current-season
result as exploratory. Keep the published method and trial unchanged.

Reproduce with scripts.nhl_home_opportunities on the private V4 root and
a fresh output directory. The first run caches a checked penalty summary.
