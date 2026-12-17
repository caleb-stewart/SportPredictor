# Forecasting goals and then picking winners

Keep the WHL average of the logistic and goal probabilities as a private pregame comparison. It gained two picks over V4 in the ten development seasons, gained two in each later season and improved both probability scores in aggregate in each window. The gains are small enough to be consistent with chance. The NHL average fell one correct pick short in development and stays offline. The separate [NHL linked comparison](schedule-strength.md) continues.

## Matched results

| League and method | Development correct | Recent correct | Recent log loss | Recent Brier |
| --- | ---: | ---: | ---: | ---: |
| WHL V4 and logistic control | 4,580 | 717 | 0.63099 | 0.22167 |
| WHL logistic with matchup features | 4,579 | 719 | 0.62974 | 0.22118 |
| WHL goal model | 4,578 | 722 | 0.62887 | 0.22092 |
| WHL average | 4,582 | 721 | 0.62978 | 0.22123 |
| NHL V4 | 7,309 | 1,052 | 0.67424 | 0.24085 |
| NHL logistic control | 7,301 | 1,059 | 0.67407 | 0.24077 |
| NHL logistic with matchup features | 7,308 | 1,056 | 0.67396 | 0.24072 |
| NHL goal model | 7,304 | 1,063 | 0.67384 | 0.24062 |
| NHL average | 7,308 | 1,065 | 0.67380 | 0.24062 |

Development covers 7,056 WHL and 12,200 NHL games in 2015–16 through 2024–25. Recent covers 1,128 WHL and 1,847 NHL games in 2025–26 and the partial season through December 14, 2026. Both windows were previously examined. The development screen requires at least as many correct picks as V4 and lower log loss and Brier score. All recent simultaneous weekly 95% accuracy intervals against V4 include zero, including −0.62 to +1.33 percentage points for the WHL average. It also left the mean probability for the 46 strongest current WHL home favorites near 75% despite only 27 wins. The [confidence concern](confidence-audit.md) remains.

## Method and limits

Fit separate ratings for each team's attack and defense with the [linked update](schedule-strength.md). Observe goals, shots and the indicator for four or more goals, centered around fixed defaults. Price every game on a date before applying any of its results. Compare an ordinary logistic model using the original combined V4 features with one also using the matchup differences. Reproduce the original logistic probabilities to within 1e-10. In the NHL the V4 blend also has a tree component.

Fit a regularized Poisson regression with one row per side, the side's matchup values, a home indicator and the original features oriented toward that side. Use all earlier seasons, refitting before each test season. Assume independent goal counts and split predicted ties equally when calculating the win probability from the difference. The observed data include overtime and shootout decisions and empty-net goals. The resulting rates are proxies for final scoring. They do not estimate regulation scores or shot-level expected goals. The average gives equal weight to the resulting probability and the unmodified logistic control.

## Private use

Run in the backend environment with a trusted, verified archive.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$HOME/.local/share/sportpredictor/v4"
python -m scripts.goal_replay "$root" "$root/research/goal-copy"
sha256sum "$root/research/goal-copy/whl-spec.json"
```

The pregame model is fitted through December 14, 2026. The worker requires the pinned WHL specification in `daily/20261214/goals/final`, a matching archived V4 prediction and schedule snapshot, resolved earlier dates and a future scheduled start in the same season. It records each first forecast and goal rates under `goal-trial`. The latest report's `leagues.whl.goal_trial` compares the average and the goal model separately against V4 and against available app picks by version. Use the [two disjoint review blocks](player-development.md) of 100 games and the [existing decision criteria](season-replay.md). No automatic promotion occurs.

Official statistics provided by [Western Hockey League](https://leaguestat.com), powered by [HockeyTech](https://hockeytech.com). NHL research includes NHL GameCenter, goalie reports and [MoneyPuck.com](https://moneypuck.com/data.htm).
