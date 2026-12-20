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

## December 20 findings

| Estimate | V4.1 screen / check / recent | Fourteen screen / check / recent |
|---|---:|---:|
| No change | 2,726 / 2,396 / 1,077 | 2,729 / 2,393 / 1,093 |
| Qualification chance | 2,720 / 2,397 / 1,084 | 2,712 / 2,396 / 1,093 |
| Qualification swing | 2,728 / 2,396 / 1,077 | 2,718 / 2,393 / 1,095 |
| Final 20 | 2,725 / 2,399 / 1,077 | 2,726 / 2,399 / 1,094 |
| Division lead | 2,720 / 2,388 / 1,078 | 2,725 / 2,389 / 1,085 |
| Combined | 2,706 / 2,392 / 1,073 | 2,713 / 2,384 / 1,086 |
| Fixed | 2,724 / 2,396 / 1,079 | 2,730 / 2,395 / 1,093 |

The initial choices were qualification swing for V4.1 and the fixed
rule for 14 inputs. Both had zero net change across recent games, with
simultaneous weekly intervals of ±0.70 and ±0.89 percentage points.
Neither changed the count correct on the 327 late games.

Increasing simulation draws to 1,024 kept both choices and their
recent counts unchanged. The combined adjustment changed 23 recent
picks on the 14-input reference. Its partial 350/566 became 348/566
and the recent total went from 1,086 to 1,085. Do not promote.
Reproduce using python -m scripts.nhl_playoff_pressure, the V4 root
and a fresh directory. For the sensitivity check pass 1024 to design.
