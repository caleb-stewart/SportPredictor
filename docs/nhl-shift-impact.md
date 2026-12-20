# NHL five-on-five skater impact

## Protocol before evaluation

Use [SportsDataverse shift changes](https://sportsdataverse-py.sportsdataverse.org/docs/nhl/reference/loaders/other)
and [MoneyPuck.com shots](https://moneypuck.com/data.htm) from 2015–16 through December 18, 2026.
[Regularized adjusted plus-minus](https://www.degruyterbrill.com/document/doi/10.1515/1559-0410.1447/html)
motivates separating skater effects from those of teammates and opponents.
Measure share of unblocked shots, expected goals and goals per observed
shot at five-on-five. These are conditional shares, not rates per minute.

Use the lineup immediately before a shot, requiring five skaters and a
goalie per side, matched shooter, defending goalie, teams, date and game.
Exclude empty nets, overtime and games with fewer than 30 matched attempts
or less than 80% matched. For each month regress signed shot outcomes on
the difference of on-ice skater indicators, accounting for home advantage,
score margin and period. Fit on earlier months, with a 300-day half-life
and ridge penalty 1,000 for skaters. Carry individual ratings across trades.
Project each team's lineup using the last five verified games of that season
and compare to the last 25. Do not use target-game participation.

Test each impact channel and all three jointly, plus the difference from
longer-run lineups. Learn log-odds corrections only on earlier seasons.
Keep V4.1 where either side has fewer than five eligible games. Select
on 2018–21 by correct winners then log loss, requiring no loss of accuracy
and improved Brier and log loss over baseline. Compare with 2022–24 and
2025–26 season starts including the partial current season. Retain every
game in the denominator. Report changes and simultaneous weekly intervals.
These periods are already explored and cannot establish prospective success.
