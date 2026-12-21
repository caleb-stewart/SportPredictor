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

## Results

The original penalty counts matched the opportunity calculation before
the adjustment for every game. The reconstructed original win
probabilities agreed to within 1e-10.

| Correct picks | Screen / 4,533 | Check / 3,936 | Recent / 1,896 | 2025 / 1,312 | 2026 / 584 |
|---|---:|---:|---:|---:|---:|
| Original | 2,718 | 2,381 | 1,114 | 747 | 367 |
| Short | 2,719 | 2,382 | 1,111 | 746 | 365 |
| Long | 2,717 | 2,384 | 1,108 | 743 | 365 |
| Change in deployment | 2,715 | 2,386 | 1,117 | 748 | 369 |
| Half change | 2,713 | 2,382 | 1,116 | 748 | 368 |
| Projected goals only | 2,713 | 2,381 | 1,115 | 747 | 368 |

The screen retained the original. The full change in deployment gave
63.18% in the partial season and 58.91% over both recent seasons.
It corrected six calls and lost three. Every changed pick had an
original probability within 0.10 percentage points of even. Its recent
simultaneous 95% interval for improvement was −0.32 to +0.63 percentage
points. It worsened Brier and log loss in both early periods, and
again in the partial season. Keep the prospective rule unchanged.

Reproduce with python -m scripts.nhl_roster_opportunities using the
private V4 root and a new destination.
