# Can a change of shooters or goalies help the NHL forecasts?

## Design recorded before fitting

Use the same [MoneyPuck.com](https://moneypuck.com/data.htm) shots, game checks, earlier-season shot regression and full-schedule evaluation as the [shot context comparison](nhl-shot-context.md). Estimate individual finishing and goalie performance from goals minus shot probability, divided by the sum of Bernoulli variances plus a prior precision. This is a single Newton step from zero in a logistic model with shot log odds as an offset. Use log-odds prior standard deviations of 0.25 for shooters and 0.10 for goalies. Positive goalie effects mean better prevention. Retain 70% of a player's evidence each offseason, following players across trades. Unknown IDs have zero effect.

Project the next team's shot opportunities from the most recent 5 and 20 validated games. Use only earlier dates. Weight by expected scoring variance per game to express the effect in goals. Include a projected goalie rotation based on each team's first goalie facing a shot in the last ten validated games. Downweight the previous starter to a quarter of their weight on consecutive dates. This is an estimate of the next starter, never a lookup from the target box.

Compare finishing, goalie quality, estimated rotation, recent changes from the longer window, and a joint model. Apply the shot context study's selection, fallbacks, weekly intervals and independent check windows unchanged. Keep V4.1 on the website during this work. The aim remains at least 62% on all games with independent pregame verification.

## December 19 comparison

| Predictor | Screen / 4,533 | Check / 3,936 | Recent / 1,847 | Recent log loss |
|---|---:|---:|---:|---:|
| V4.1 | 2,726 | 2,396 | 1,060 | 0.673907 |
| Shooters | 2,729 | 2,371 | 1,058 | 0.674628 |
| Goalies | 2,745 | 2,402 | 1,061 | 0.674504 |
| Rotation | 2,747 | 2,399 | 1,064 | 0.674365 |
| Changes | 2,717 | 2,409 | 1,063 | 0.673899 |
| Joint | 2,735 | 2,378 | 1,049 | 0.674953 |

The selected joint model lost 18 winners on the check and 11 recently. Rotation picked up 21, 3 and 4 winners in the three periods but its probability scores deteriorated on the screen and in the pooled recent period. It tied V4.1 in 2025–26 and gained all four winners in the partial season. The simultaneous 95% weekly interval for the recent change was −1.12 to +1.55 percentage points. Treat rotation as a research lead only. Reproduce using python -m scripts.nhl_shot_talent with the same root and a fresh destination.
