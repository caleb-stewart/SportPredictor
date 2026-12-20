# Exact start times and recovery

[Evening-game travel research](https://pubmed.ncbi.nlm.nih.gov/28568314/) and [Bourgon and colleagues on penalties](https://pubmed.ncbi.nlm.nih.gov/41612815/) motivate measuring exposures at game time. The existing travel study used time-zone changes between nominal home cities and calendar days. Here the [jjerlee game archive](https://huggingface.co/datasets/jjerlee/nhl-analytics) supplies scheduled UTC start times for 14,047 regular-season games. The V4.1 baseline includes [MoneyPuck.com](https://moneypuck.com/data.htm) expected goals.

## Plan

Use exact scheduled gaps in hours to model back-to-back turnarounds, crowding in the preceding week, and recovery after overtime. Compare scheduled starts to each club's home time and the time zone of its last game. Use estimated acclimation by one hour per 24 hours of rest after the first day. The current opponent's hometown stands in for the road venue. Actual flights, neutral venues, changed schedules and individual sleep are unknown.

Test five groups of pregame features as regularized offsets learned from earlier seasons. Use recovery gaps, workload and overtime, timing in each team's nominal home zone, estimated acclimation, and a joint correction. Reset histories each season, leaving the baseline unchanged if either team has yet to play. Use every game for scoring. Require initial accuracy at least V4.1 and improved log loss and Brier over 2018–19 to 2021–22. Rank by correct count then log loss. Check 2022–23 through 2024–25, 2025–26 and partial 2026–27 to December 14 separately and the last two combined with paired weekly intervals. Also count corrections and new errors on games with previously unanimous forecasts. Never use the result of the current game to choose a method. This is a retrospective test only.

## Results on December 20

| Predictor | Screen / 4,533 | Check / 3,936 | Recent / 1,847 | Log loss | Unanimous errors fixed / added |
|---|---:|---:|---:|---:|---:|
| V4.1 | 2,726 | 2,396 | 1,060 | 0.673907 | 0 / 0 |
| Hours of recovery | 2,736 | 2,390 | 1,048 | 0.673722 | 3 / 6 |
| Density and overtime | 2,713 | 2,391 | 1,052 | 0.673828 | 0 / 0 |
| Nominal home clock | 2,722 | 2,395 | 1,059 | 0.673153 | 1 / 3 |
| Acclimation | 2,715 | 2,391 | 1,058 | 0.674115 | 4 / 2 |
| Joint | 2,718 | 2,375 | 1,050 | 0.673309 | 13 / 8 |

The screen selected hours of recovery, which lost six on the check and 12 recently. The simultaneous 95% weekly interval for the recent change was −1.63 to +0.33 percentage points. The joint model gained five on previously unanimous forecasts but lost 15 on disagreements. This observation was made after testing and needs independent validation. No change to the website. To reproduce, supply the [disagreement study](nhl-disagreement.md) output in research/disagreement-01 and the regulation study inputs. Run python -m scripts.nhl_puck_drop with the private V4 root and an unused output path.
