# How often does early NHL success last?

Evaluate all eight complete archived seasons starting in 2018–2025.
Split after the 584th regular season game by date then ID. This matches
the number already played in 2026–27. Include both shortened seasons and
report 2021–2025 separately. Compare V4.1, twelve, the twelve-input
opportunity rule and the expanded half adjustment. Show how often each
met 62% in early, remaining and full games. Separately check the result
when the opening games were above the target. These are historical
descriptions. The newly started prospective trial is unchanged.

Test four approaches to weighing the opportunity adjustment as more
games arrive. Use fixed half strength throughout, a linear ramp up
or down over the first 1,200 league games, and an adaptive weight.
The adaptive weight compares cumulative within-season pregame log loss
of the twelve-input method and its opportunity variant, starting with
equal odds and updating only after a complete date. Use this posterior
weight in a probability mixture. Use log odds for fixed and ramped
weights. Leave every original prediction in the evaluation, including
early dates. The ramped alternatives use the number of completed games
before each date only. Never use an eventual season length to forecast.

Select using the existing 2018–21 screen requiring no loss of winners
and improved log loss and Brier relative to twelve. Require an improvement
on all three measures on the 2022–24 check and the 1,896 recent games
before further consideration. Report paired weekly intervals for all
four comparisons. Interpret in light of many earlier tests.

## Outcome through December 20

Only 2021–22 cleared 62% in either segment for the opportunity rule.
Its opening 373/584 and remaining 470/728 were strong, but one
qualifying start cannot tell us how often that success continues.

| 2018–19 to 2025–26 | First 584 each / 4,672 | Remaining / 5,109 | Overall / 9,781 | Seasons at 62% overall |
|---|---:|---:|---:|---:|
| V4.1 | 2,785 | 3,071 | 5,856 | 1 |
| Twelve | 2,813 | 3,071 | 5,884 | 2 |
| Opportunity | 2,775 | 3,071 | 5,846 | 1 |
| Half adjustment | 2,795 | 3,066 | 5,861 | 1 |

In the last five complete seasons, the opportunity rule got 2,221/3,640
(61.02%) after the first 584 games versus 2,215 for both V4.1 and
twelve. In 2025–26 alone the opportunity rule went from 319/584 to
428/728. No reliable 62% demonstrated.

| Twelve adjustment | Screen | Check | Recent | Current |
|---|---:|---:|---:|---:|
| None | 2,744 | 2,393 | 1,107 | 360 |
| Midpoint | 2,732 | 2,384 | 1,112 | 363 |
| Increasing | 2,734 | 2,392 | 1,110 | 363 |
| Decreasing | 2,726 | 2,393 | 1,112 | 364 |
| Adaptive | 2,728 | 2,387 | 1,110 | 363 |

No alternative passed the screen. Even the five-win recent gains have
a simultaneous weekly 95% interval of −0.42 to +0.95 percentage points.
Keep the prospective trial unchanged. Run scripts.nhl_season_transfer
with the private V4 root and a fresh output directory to reproduce.
