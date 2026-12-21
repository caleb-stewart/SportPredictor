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

## Results through December 20

| Period by season start | Variants reaching 62% / 101 | Highest observed result | Joint 95% interval for that model |
|---|---:|---:|---:|
| 2018–21 | 0 | 2,745 / 4,533 | 58.37–62.74% |
| 2022–24 | 0 | 2,410 / 3,936 | 59.27–63.19% |
| 2025 | 0 | 753 / 1,312 | 53.78–61.01% |
| 2026 | 20 | 369 / 584 | 57.64–68.73% |
| 2025 together with 2026 | 0 | 1,117 / 1,896 | 55.67–62.16% |

The highest score refers to a different model in different rows.
Only the last two rows share the same leader, the change in deployment
applied to power-play chances. That model averaged 58.84% predicted
favorite probability and 58.91% accuracy over 38 recent weeks. It gained
three winners over the original opportunity method with a simultaneous
interval from −2.42 to +2.74 percentage points. It needs another 59
winners to reach 1,176 correct on this sample. No alternative improved
all three metrics over the original in all three periods. No model's
accuracy interval cleared 62% even in the current season.

Reproduce using python -m scripts.nhl_joint_evidence with the private
V4 root and an unused destination. The comparison file contains all
525 rows. No game or user records are included in that file.
