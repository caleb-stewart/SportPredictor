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
