# How much team history to use

Retain all prior seasons for the [WHL season features](season-replay.md) and [NHL linked opponent ratings](schedule-strength.md) in future comparisons. Neither model improved its recent winner count or either probability score when fitted on fewer seasons. Keep checking the [skater training window](earlier-player-seasons.md) separately.

The comparison refits each logistic model before each season. Team ratings and other pregame features are identical across training windows. Use all available games since 2007–08, the prior six or three seasons, or give older data a half-life of three seasons. Weight both the scaler and classifier. Normalize weights to the all-history sample size to keep regularization equivalent. Cross-check every standard logistic prediction against the original archive. The NHL V4 reference includes a tree model, so the standard NHL logistic control differs from V4.

| League and model | All prior | Prior six | Prior three | Half-life of three |
| --- | ---: | ---: | ---: | ---: |
| WHL team, development | 4,580 | 4,568 | 4,547 | 4,565 |
| WHL season, development | 4,570 | 4,560 | 4,544 | 4,582 |
| NHL team, development | 7,301 | 7,315 | 7,286 | 7,310 |
| NHL linked, development | 7,316 | 7,286 | 7,269 | 7,297 |
| WHL team, recent | 717 | 717 | 725 | 720 |
| WHL season, recent | 727 | 723 | 717 | 722 |
| NHL team, recent | 1,059 | 1,053 | 1,052 | 1,061 |
| NHL linked, recent | 1,068 | 1,053 | 1,057 | 1,056 |

Cells count correct winners on the same games. Development covers 7,056 WHL and 12,200 NHL games in 2015–16 through 2024–25. Recent covers 1,128 WHL and 1,847 NHL games in 2025–26 and 2026–27 through December 14. The recent periods informed the choice of models and are exploratory.

Decay qualified against full history for the WHL season and NHL team models in development by matching or improving accuracy with lower log loss and Brier score. It subsequently lost five WHL picks and gained two NHL picks. Its log loss and Brier score worsened for both. Every recent difference from full history includes zero in the simultaneous weekly 95% intervals for the three window choices within that model.

## Reproduction

Use the backend environment with the verified private snapshot. Each run writes a fresh directory containing game forecasts, summary metrics by year, paired intervals and source hashes.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$HOME/.local/share/sportpredictor/v4"
python -m scripts.training_windows "$root" "$root/research/window-copy"
```

Official statistics provided by [Western Hockey League](https://leaguestat.com), powered by [HockeyTech](https://hockeytech.com). NHL research includes NHL GameCenter, goalie reports and [MoneyPuck.com](https://moneypuck.com/data.htm).
