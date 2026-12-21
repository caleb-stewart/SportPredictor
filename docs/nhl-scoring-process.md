# NHL scoring as a sequence of changes in goal margin

## Plan before scoring

Does a team that plays well from behind win more games than its overall
scoring record suggests? Can we avoid overvaluing goals in the final
minutes? The [hockey Markov model](https://www.tandfonline.com/doi/abs/10.3138/infor.52.2.39)
and [goal arrival study](https://www.degruyterbrill.com/document/doi/10.2202/1559-0410.1064/html)
motivate a game simulation in continuous time. This is a separate
implementation using score, time and team history.

Use regulation sequences from the frozen [NHL archive](https://huggingface.co/datasets/jjerlee/nhl-analytics)
and [SportsDataverse](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/nhl_pbp_lite)
for the final two dates. Check the overlap. Reconcile the scoring side
and regulation totals with the verified games. Exclude invalid sequences
from updates and keep every game for grading including OT and shootouts.
Use the [opportunity study](nhl-home-opportunities.md) predictions including
inputs from [MoneyPuck.com](https://moneypuck.com/data.htm).

Predict the day's games before updating. Learn home and away rates
per hour separately in the first 55 and last five minutes, splitting
home margin into five groups from two or more behind through two or
more ahead. Start with eight hours per cell at 3.1 and 2.8 goals per
hour. Estimate attack and opponent defense by events relative to
expected counts for time spent in each state. Use 45 prior goals,
35 games per half-life and half carry across summers. For team-specific
score effects pool by trailing, tied and leading with 25 prior goals
centered on each club's overall estimate. For shot strength count goals
and saved shots at one tenth weight, with a separate league expectation.

Compare six win probabilities from zero initial margin with even odds
after regulation ties. Use constant rates, score and time effects with
the same overall team ratings, team-specific score effects, team
ratings excluding the last five minutes, shot ratings and an equal
geometric blend of shot and goal ratings. Use V4.1 when either team
has fewer than five usable earlier games. Also test corrections to
V4.1, twelve, twelve with opportunities and half-adjusted fourteen.
Test the difference in log odds from each starting forecast for every
variant plus the five changes from constant rates together as a seventh
correction. Fit only on earlier seasons.

Select by correct winners then log loss in 2018–21 season starts subject
to no fewer correct and improved log loss and Brier. Compare again in
2022–24, 2025 and 2026 through December 20. Use paired calendar weeks
with simultaneous bands across the family. These repeatedly examined
games cannot confirm the prospective target. Leave live picks unchanged.
