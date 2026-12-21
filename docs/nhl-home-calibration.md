# Home ice and calibration

## Evaluation plan

The home win fraction was below the average forecast by about two
percentage points in 2025–26 and so far in 2026–27. It was above the
forecast in 2024–25. These observations motivated the study. Do not
use the observed gap to change thresholds for those seasons.

Compare V4.1, the twelve-input model, fourteen inputs and the half
adjustment on all regular season games. For each, run an online logistic
calibration with the frozen forecast as offset. Estimate an intercept
only, intercept plus log-odds slope, and intercept with a team-specific
home advantage. Use a normal prior for the intercept with standard
deviation 0.08, slope change 0.25 and team effects 0.10. Estimate from
one Newton step around the starting probabilities using exponentially
discounted gradient and curvature, with a 365-day half-life. A team's
stronger home advantage appears as positive home-side errors in its
home and away games alike. Allocate half to each side. Also compare
season-only intercepts and an intercept using just close games (within
five probability points of even), applied only to similarly close games.
Require at least 100 previous observations for an adjustment.

All games on a date see the same accumulated information. Outcomes
only update the next date. Select on 2018–21 by correct picks then log
loss, requiring at least baseline accuracy and better Brier and log loss.
Report the 2022–24 check and 2025–26 through December 20, the last two
season starts. Correct weekly intervals across all 20 comparisons.
Report losses and gains from close calls separately. Historical screens
cannot justify promotion on their own.

## Results

None of the four screens selected a calibration. Each row reports correct
winners for 1,896 recent games. The last column is the largest count in
the 584-game current season across the five alternatives for that row.

| Starting method | Original | League | Slope | Venue | Season | Close | Current best |
|---|---:|---:|---:|---:|---:|---:|---:|
| V4.1 | 1,089 | 1,091 | 1,090 | 1,085 | 1,094 | 1,090 | 356 |
| Twelve | 1,107 | 1,105 | 1,107 | 1,098 | 1,098 | 1,106 | 362 |
| Fourteen | 1,106 | 1,103 | 1,105 | 1,100 | 1,100 | 1,107 | 362 |
| Half adjustment | 1,111 | 1,103 | 1,106 | 1,104 | 1,100 | 1,103 | 358 |

The fourteen-member close correction fixed ten but lost nine recent
calls. Log loss rose from 0.67222 to 0.67231. The simultaneous 95%
interval spans −0.97 to +1.07 percentage points. The apparent gap in
home advantage is insufficient reason to change picks. Reproduce with
scripts.nhl_home_calibration and the pinned private sources.
