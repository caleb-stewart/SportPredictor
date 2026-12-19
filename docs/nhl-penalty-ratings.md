# Estimating penalty risk against the next opponent

## Forecast design

Can a club draw penalties against a disciplined opponent? Use the [audited penalty definitions](nhl-discipline.md). Model noncoincident two-minute calls in regulation with separate attacking (drawn) and defending (committed) effects. Include two-minute bench penalties. Divide calls into obstruction, physical contact, and other. Compare forecasts from the two directions of the matchup, including a difference in predicted opportunities. A club's drawn rate is measured from calls against its opponents.

Use a Poisson log intensity for each side comprising an intercept for home or away, that team's propensity to offend and the other team's tendency to draw calls. Initialize at three minors per side (1.5 obstruction, 0.75 contact and 0.75 other). Update intercepts by 0.002 times the prediction error and team effects by 0.02 times the prediction error with 2% per-game decay. Regress team effects halfway to zero over the summer. Forecast a full date before considering any outcomes. Keep the previous discipline study's five game minimum, season-based regression, screening and evaluation.

Test the expected opportunity difference, separate committed and drawn ratings, predicted opportunities by type, and a combined penalty correction. Also test the predicted difference as a fixed 0.09 log odds shift per extra opportunity. Retain all V4.1 forecasts where data are insufficient. Require agreement between archive and Home Lab counts by type before considering a live trial. All historical comparisons are exploratory. Data from NHL GameCenter, [jjerlee](https://huggingface.co/datasets/jjerlee/nhl-analytics) and [MoneyPuck.com](https://moneypuck.com/data.htm).

## Replay results

All 535 official game summaries matched the archive by team and type. The joint correction screened first and gained nine, lost eight and gained three correct picks across successive periods. The recent simultaneous weekly 95% interval was −0.99 to +1.31 percentage points. Retain only for private validation.

| Predictor | Screen / 4,533 | Check / 3,936 | Recent / 1,847 | Recent log loss |
|---|---:|---:|---:|---:|
| V4.1 | 2,726 | 2,396 | 1,060 | 0.673907 |
| Opportunities | 2,727 | 2,397 | 1,061 | 0.673837 |
| Ratings | 2,730 | 2,378 | 1,069 | 0.673241 |
| Types | 2,727 | 2,400 | 1,055 | 0.674714 |
| Joint | 2,735 | 2,388 | 1,063 | 0.674175 |
| Fixed | 2,719 | 2,395 | 1,054 | 0.674587 |

Reproduce with python -m scripts.nhl_penalty_ratings, the private V4 root and a fresh destination. Keep spec.json private. The coefficients use seasons through 2025–26. The state includes only outcomes through December 14. Replaying every eligible 2026–27 forecast with frozen weights must agree within 1e-12.

## Private trial

The worker records the frozen joint model against the matching V4.1 pregame receipt 10–70 minutes before scheduled start, beginning at 20:30 UTC on December 19. Only earlier verified finals with complete regulation summaries update team ratings. The worker stores the counts for each qualifying game in the input snapshot. An incomplete penalty summary omits that update. It cannot erase a scheduled prediction or a verified final from evaluation. The report counts missing forecasts against accuracy and reports the paired Brier scores separately. No published probabilities change.

Install a clean Git archive of scripts, services and ops/v4 under the Home Lab penalty-worker directory with the private spec.json at its root. Point current at this commit and use the sportpredictor-nhl-penalty service and timer. Output goes to daily/20261214/nhl-penalty-trial. The worker queries the existing database read-only and makes no external requests. Disabling the timer stops collection. The study ends at the season boundary, July 1, 2027.
