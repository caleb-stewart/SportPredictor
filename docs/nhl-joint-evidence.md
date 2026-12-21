# Assess the December 21 model comparisons together

Combine the 34 [scoring](nhl-scoring-process.md), 32 [depth](nhl-team-depth.md),
ten [season pooling](nhl-season-robustness.md), 20 [skater](nhl-skater-penalties.md)
and five [power-play](nhl-roster-opportunities.md) comparisons. Retain the
four reference forecasts. Use the frozen report keys and verify every
model's correct count and every game's date, season, outcome and baseline
probabilities against the archived predictions. Keep all games.

For each period separately resample calendar weeks with replacement
10,000 times. Each draw samples all methods together and uses the actual
number of games in the sampled weeks. Compute simultaneous 95% bands
from the maximum absolute deviation in accuracy over all 105 forecasts,
and separate simultaneous bands for gains over the original opportunity
forecast. Compare average predicted favorite probability and accuracy.
Compute the number of variants reaching 62% on each period, and how
many beat the prospective rule in every period on accuracy, Brier and
log loss. Include the initial screen, check and recent periods in
that last test. Also report recent seasons individually.

The current-season result has already been examined. These intervals
assume exchangeable weeks. They cover this comparison only and cannot
correct for previous studies, design changes or a future distribution
shift. Do not use this analysis to select a replacement.
