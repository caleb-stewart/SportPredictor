# Rink effects and five-on-five events

## Plan

[Schuckers and Macdonald](https://arxiv.org/abs/1412.1035) describe
differences in NHL event counts by rink. Check all available regular
season game IDs, dates, scores and team codes in the
[SportsDataverse game archive](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/nhl_game_info)
against the locked forecasts and final scores. Use rink names only
after completed games. Distinct names are separate locations, so a
renaming loses some historical precision.

Use [MoneyPuck.com](https://moneypuck.com/data.htm) paired five-on-five
counts for hits, takeaways, giveaways and defensive-zone giveaways,
on-target shots, misses and blocks, rebounds, freezes and play continued
inside and outside the zone. Require matched sides, exposure and valid
numbers. Fit separate online Poisson rates for home and away. Estimate
team production and opponent allowance per 50 minutes plus a shared
rink effect on both sides. Initialize intercepts with 100 games of
prior exposure. Update by count residual divided by prior expected
count floored at one. Use steps 0.002 for intercept, 0.025 for either
team, and 0.02 for the rink on mean two-sided error. Decay teams by
1% per outing and halve across summers. Retain 75% of rink effects
between seasons. Fit a second series without the rink contribution.

Use home minus away expected rates in a neutral rink and the same
league context. Compare the complete set without rink adjustment, and
with rink adjustment by possession, shots, loose puck outcomes, all
together and the difference between corrected and uncorrected features.
Use prior seasons for all winner coefficients, keep original probabilities
until each club has five boxes and score all fixtures. Apply to V4.1,
twelve, opportunity and half. Select on 2018–21 using the existing
screen. Require gains in wins and both probability scores in 2022–24
and the 1,896 most recent games. Use weekly intervals across all 24
comparisons. Leave the new trial fixed.
