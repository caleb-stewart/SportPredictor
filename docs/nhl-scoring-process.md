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

## Results

The two sources covered 566 common games. All scoring sides agreed,
with one goal clock differing by a second and 88 saved-shot records
present on just one side of the comparison. Replacing the entire
overlap changed two picks in the standalone shot model and none in the
other 33 comparisons. Of 14,096 games, 14,094 supplied usable sequences.
Games 2017020879 and 2019020876 were graded but omitted from updates.

| Correct winners | Screen / 4,533 | Check / 3,936 | Recent / 1,896 | Current / 584 |
|---|---:|---:|---:|---:|
| V4.1 | 2,726 | 2,396 | 1,089 | 355 |
| Constant scoring | 2,688 | 2,340 | 1,035 | 348 |
| Time and score | 2,686 | 2,341 | 1,041 | 348 |
| Team score effects | 2,687 | 2,346 | 1,037 | 349 |
| First 55 minutes | 2,683 | 2,336 | 1,035 | 348 |
| Shots | 2,608 | 2,343 | 1,055 | 347 |
| Shot and goal blend | 2,669 | 2,348 | 1,060 | 348 |
| V4.1 with shot adjustment | 2,716 | 2,395 | 1,102 | 361 |
| Twelve with opportunity adjustment | 2,718 | 2,381 | 1,114 | 367 |
| Same with scoring contrasts | 2,721 | 2,376 | 1,098 | 361 |
| Half-adjusted fourteen | 2,722 | 2,388 | 1,111 | 360 |
| Same with scoring contrasts | 2,731 | 2,380 | 1,099 | 353 |

The screen kept V4.1 and twelve as is and selected scoring contrasts for
the other two baselines. Both selections lost ground in both later
periods. Adding shots to V4.1 gained 13 recent winners but lost ten in
the screen and one in the check. Its simultaneous 95% interval for the
recent gain ranged from −1.84 to +3.21 percentage points. None warrants
changing the live trial.

Reproduce with python -m scripts.nhl_scoring_process using the private
V4 root and a fresh destination.
