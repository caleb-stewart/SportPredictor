# Does playoff position help forecast game winners?

## Preregistered replay design

[Tournament incentives research](https://www.sciencedirect.com/science/article/pii/S0167487017306001)
motivates measuring the changing stakes of a win. No inference about
individual effort or intentional losing is possible from this study.

Reconstruct standings through the preceding date using two points for
a win and one for an overtime or shootout loss. Use each year's original
season length, including 82 in 2019–20. Use the
[NHL qualification format](https://www.nhl.com/info/standings-info/playoff-format)
and [2020–21 exception](https://www.nhl.com/news/nhl-nhlpa-2020-21-season-plan-319844948).
Keep teams on their historical alignment. No future opponents or
outcomes. Use the opponent in the current fixture only.

Approximate final totals over 512 shared simulations per game. Shrink
points per game toward 1.115 with 30 games of weight. Use a normal
approximation with standard deviation 0.93 per game and random tie
breaks. Condition once on a regulation home win and once on a regulation
away win. Measure changes in qualification probability, the chance of
being near certain to qualify or miss, and division lead stakes.
These are proxies, not official clinching or elimination calculations.

Compare regularized offsets using playoff probability, the change
from winning, likely elimination and qualification in the final 20
games, seeding, and a combined adjustment. Add a fixed rule of 0.1
log odds toward a club with meaningful playoff uncertainty versus
a club with estimated chances below 5% or above 95% in the last ten
games. Use V4.1 and the existing 14-input rule separately. Fit from
prior seasons only with the same screen, check and recent comparison
as the [preseason study](nhl-preseason-strength.md). Evaluate the
whole schedule including the early games with little playoff pressure.
Report simultaneous weekly intervals and the late-game contribution.
Data include NHL results from [jjerlee](https://huggingface.co/datasets/jjerlee/nhl-analytics)
and earlier forecasts using [MoneyPuck.com](https://moneypuck.com/data.htm).
