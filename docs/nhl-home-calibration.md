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
