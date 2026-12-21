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
