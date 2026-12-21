# Apply skater estimates before projecting power plays

The [player penalty test](nhl-skater-penalties.md) found smaller penalty
errors in the last two seasons using differences in projected deployment.
Can we translate that information to goals by including power-play quality?

Preserve the original [opportunity forecast](nhl-home-opportunities.md)
including [MoneyPuck.com](https://moneypuck.com/data.htm) inputs. Verify
its probability on all games before comparing variants. The home team's
penalty increases the away team's expected opportunities and conversely.
Use the previous study's short, long and difference adjustments. Recompute
the forecast change in total opportunities, interaction with the favorite,
interaction with power-play quality, and projected difference in goals and
expected goals. Retain type-specific predictions as those have no fitted
player adjustment. Fit the entire correction using earlier seasons.
Separately test only the projection change for the difference method,
and half of the full difference method. Leave the original opportunities
in place whenever player history is missing.

Use the [original review periods](nhl-scoring-process.md) and all games.
Select by winners then log loss subject to the same probability criteria
against the original opportunity method. Use weekly simultaneous intervals
for the five comparisons. The input was chosen after viewing the results
of earlier experiments. No change to the prospective study.
