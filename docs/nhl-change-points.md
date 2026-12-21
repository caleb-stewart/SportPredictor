# Changing NHL team strength

## Plan before scoring

Use an adaptation of [Adams and MacKay's online changepoint method](https://arxiv.org/abs/0710.3742)
to infer how much recent evidence for each team still applies. Test
whether changes in results and chance creation justify moving away from
V4.1 or the expanded half adjustment. Never use the current outcome to
set the current forecast.

For each baseline, measure signed surprises in winners, capped goal
differential and [MoneyPuck.com](https://moneypuck.com/data.htm) expected
goal differential, including five-on-five. For margins standardize using
only earlier seasons' fit against forecast log odds. Treat standardized
errors as noisy observations of a team shift. Start each season with
mean zero and standard deviation 0.4, and give each subsequent game
a 4% prior chance of a reset. Integrate over possible last reset dates.
Use a Gaussian working likelihood with unit observation variance. Cap
surprises at three standard deviations. No update on missing channels.

Test posterior mean differences separately for wins, goals and both
chance measures together. Also test the four jointly, then include
changes in estimated reset probabilities and uncertainty. As a control,
use a no-reset running estimate for all four. Require five previous games
per side each season and at least 500 eligible examples in earlier seasons
to fit a correction. Keep each starting forecast elsewhere. Select each
baseline's method on 2018–21 by correct count then log loss, requiring
at least as many correct calls and improved Brier score and log loss.
Report 2022–24 and 2025–26 season starts including the current partial
season through December 18, 2026, using simultaneous paired weekly
intervals. Count fixes and losses for games with unanimous original
votes. These are retrospective comparisons.
