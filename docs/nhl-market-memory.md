# NHL strength inferred from earlier market forecasts

## Plan before fitting

The [state-space model of Lopez, Matthews and Baumer](https://statsinthewild.com/wp-content/uploads/2018/11/lopezmatthewsbaumer_aoas_2018.pdf)
motivates inferring team strength from previous game prices. The
[immediate quote comparison](nhl-consensus.md) lost picks and the latest
season has limited feed coverage. Among the 1,565 unanimous games in
2025–26 plus the partial 2026–27 season the half adjustment missed 647.
A current quote reversed 94 decisions, with 44 wins gained and 50 lost.

Use the same archived [NHL partner feeds](https://huggingface.co/datasets/jjerlee/nhl-analytics)
and matching checks. Average verified pregame two-way probabilities per
game. Permit only sources from earlier calendar dates, requiring their
timestamps before their own starts. Every test predicts before updating
the filter for that date. Keep teams with fewer than three accepted
games this season at baseline. Retain every game in grading.

Compare two paired Gaussian filters. One estimates team strength from
log odds after removing a home edge of 0.16 and 0.14 for an opponent
playing on consecutive days relative to the home team. The second models
residuals to the existing forecast in log odds. Initialize independent
team standard deviations of 0.30 and 0.16, observation deviation 0.18,
within-season half-lives 120 and 30 days, and half carry between seasons.
Test half and full correction in each case. Also apply half of each
correction multiplied by the fraction of initial matchup variance removed
by prior observations. No target-game prices enter these models.

Assess against V4.1 and the half-adjusted 14-member trial independently.
Select by correct winners then lowest log loss in 2024–25, requiring
at least baseline accuracy and better log loss and Brier. Report both
following seasons through December 18, 2026 separately and pooled.
Use simultaneous weekly intervals over all six alternatives per baseline.
Check corrections to unanimous decisions and coverage without a current
quote. Archive times are not local timestamps. No retrospective promotion.

## Outcome

The filters had enough history for 1,641 of 1,878 recent games, including
498 without a qualifying current price. They did not use the current
price even when available.

| Correct winners | V4.1 screen | V4.1 recent | Expanded screen | Expanded recent |
|---|---:|---:|---:|---:|
| Starting forecast | 790 | 1,077 | 791 | 1,099 |
| Strength half | 781 | 1,058 | 782 | 1,076 |
| Strength full | 781 | 1,043 | 781 | 1,049 |
| Strength confidence | 788 | 1,061 | 785 | 1,077 |
| Residual half | 797 | 1,067 | 794 | 1,091 |
| Residual full | 793 | 1,062 | 783 | 1,090 |
| Residual confidence | 796 | 1,072 | 795 | 1,095 |

The selected half residual for V4.1 gained two and lost six unanimous
picks. The selected confidence-weighted residual for the expanded forecast
gained seven and lost seven unanimous picks. Overall it lost four in the
full 2025–26 season and broke even in the partial season. Its simultaneous
95% interval for accuracy change is −1.63 to +1.20 percentage points.
Recent log loss fell from 0.672901 to 0.672690. Neither qualifies for the
trial. Run scripts.nhl_market_memory with the V4 root and an unused
directory to reproduce both comparisons.
