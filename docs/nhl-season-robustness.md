# Pool NHL forecasts with a penalty for weak seasons

## Plan before testing

In the [depth test](nhl-team-depth.md) two consecutive periods of gains
turned into a loss. Can we protect against that reversal by limiting how
much the fitted mixture can underperform in any earlier season?

Use seven existing forecasts including V4.1, nine, twelve, twelve with
opportunities, fourteen, the half adjustment and twelve with special
teams. To avoid giving a study more weight because it tried more
variations, add one equal probability average per family. Include
home calibration, opportunity corrections to twelve, opponent graph,
referees, rink events, scoring process, skater depth and travel. For
families with multiple starting forecasts use twelve. Also test just
the seven originals. All probabilities must match on game ID, date,
season and outcome. Use the hash-pinned prior outputs which include
NHL data, [SportsDataverse](https://github.com/sportsdataverse/sportsdataverse-data),
[jjerlee](https://huggingface.co/datasets/jjerlee/nhl-analytics) and
[MoneyPuck.com](https://moneypuck.com/data.htm).

Fit nonnegative probability weights summing to one before each season
starting in 2018. Fit only on earlier seasons. Compare equal weights,
minimizing average Brier across seasons, minimizing maximum seasonal
Brier increase versus twelve, and minimizing maximum regret versus
the best single member in each past season. Add 0.0001 times the
squared distance from equal weights to each fitted objective. As a
control choose the single member with the smallest worst seasonal
regret, breaking ties by mean Brier then index. Keep twelve before
three completed seasons. Save all weights.

Select against twelve on 2018–21 by correct picks then log loss with no
loss of winners and improved Brier and log loss. Check in 2022–24 and
report recent seasons through December 20 as before. Provide intervals
over weekly blocks across ten comparisons and include full-year losses
against twelve. A season used to construct the experiment cannot serve
as independent evidence even if fitting respects the date boundary.

## Results

| Correct winners | Screen / 4,533 | Check / 3,936 | Recent / 1,896 | Current / 584 |
|---|---:|---:|---:|---:|
| Twelve | 2,744 | 2,393 | 1,107 | 360 |
| Seven equal | 2,738 | 2,382 | 1,101 | 356 |
| Seven mean | 2,733 | 2,387 | 1,097 | 354 |
| Seven worst increase | 2,735 | 2,390 | 1,108 | 360 |
| Seven regret | 2,729 | 2,392 | 1,096 | 352 |
| Seven single | 2,726 | 2,396 | 1,089 | 355 |
| Extended equal | 2,741 | 2,393 | 1,102 | 359 |
| Extended mean | 2,739 | 2,383 | 1,093 | 355 |
| Extended worst increase | 2,741 | 2,394 | 1,098 | 357 |
| Extended regret | 2,730 | 2,388 | 1,101 | 359 |
| Extended single | 2,726 | 2,396 | 1,092 | 358 |

The screen retained twelve. The extended pool minimizing the worst
increase in Brier improved that score in all three periods but lost
nine recent picks. The smaller version gained one recent pick with a
simultaneous 95% interval of −1.03 to +1.13 percentage points. It lost
one, two, three, three and five picks in the first five evaluation
seasons then gained two, zero, one and zero. Keep the existing trials.

Reproduce using python -m scripts.nhl_season_robustness with the private
V4 root and a fresh destination.
