# Does more history improve hockey picks?

In the December 16, 2026 replay, adding the 2021–22 and 2022–23 regular seasons to the NHL stack gave **seven additional correct picks in 1,832 games**. The estimated gain was 0.38 percentage points. A paired bootstrap by calendar week gave a 95% interval from −0.76 to +1.49 points. This sample leaves a small loss and a modest gain plausible. There is little evidence for extending the window just to raise winner accuracy.

## Head-to-head test

Fit each league separately on games before July 1 of the evaluation year. Keep the fitted model fixed for the season and update team history after each game day. Repeat for 2025–26 and 2026–27 through December 14. This differs from the live trainer's moving 80/20 split and from a log of actually published picks. Some recent games were also examined in earlier experiments.

| League and replay | 2025–26 | 2026–27 to date | Combined | Log loss | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| NHL home team | 52.12% | 51.78% | 52.02% | — | — |
| NHL Elo | 52.66% | 59.25% | 54.59% | 0.6919 | 0.2490 |
| NHL V3 with stored history | 54.28% | 60.00% | 1,025 / 1,832 (55.95%) | 0.6871 | 0.2469 |
| NHL V3 plus two seasons | 54.59% | 60.56% | 1,032 / 1,832 (56.33%) | 0.6837 | 0.2454 |
| NHL V3 since 2021 only | 53.97% | 58.13% | 1,011 / 1,832 (55.19%) | 0.6828 | 0.2449 |
| NHL new ratings model since 2007 | 54.97% | 60.00% | 1,034 / 1,832 (56.44%) | 0.6750 | 0.2412 |
| WHL home team | 54.50% | 51.16% | 53.46% | — | — |
| WHL Elo | 66.36% | 56.65% | 63.34% | 0.6607 | 0.2334 |
| WHL V3 since 2022 | 67.28% | 56.07% | 710 / 1,113 (63.79%) | 0.6437 | 0.2252 |
| WHL V3 since 2007 | 64.28% | 55.20% | 684 / 1,113 (61.46%) | 0.6524 | 0.2307 |
| WHL new ratings model since 2007 | 67.41% | 56.65% | 713 / 1,113 (64.06%) | 0.6309 | 0.2215 |

Lower log loss and Brier scores mean better probability estimates. Each comparison uses the same games for every method. V3 requires 15 prior games per team, which removes 15 games per league from 2025–26. Both V3 replays use the production stack fitting routine with the usual five time splits, 600-game minimum and time-CV selection. The independent CatBoost and gradient boosting comparison models are skipped. NHL stored history includes 304 games from 2017–18 and regular seasons from 2023–24 onward. Adding two seasons keeps those 304 games. The continuous variant drops them. The WHL tests use regular-season finals only, so neither version exactly recreates the live WHL training set.

## Independent test over 12 earlier seasons

A second model learns a separate logistic regression per league from pregame Elo, opponent-adjusted goal and shot margins, rest, back-to-backs and recent schedule load. Ratings move halfway toward league average each offseason. At each season boundary from 2013–14 through 2024–25, reset both the rating history and training rows to either the preceding three seasons or all available years from 2007–08. Use one prediction per game. The 95% intervals below use 5,000 paired resamples of calendar weeks. They describe sampling uncertainty for the observed forecasts and do not account for every source of season-to-season change.

| League | Games | Prior three | All prior | Change in correct picks | 95% interval in percentage points |
| --- | ---: | ---: | ---: | ---: | ---: |
| NHL | 14,660 | 59.17% | 59.06% | −17 | −0.48 to +0.27 |
| WHL | 8,640 | 64.77% | 64.95% | +16 | −0.20 to +0.58 |

## Can we identify stronger picks?

Use the new long-history model on every available game, including teams with fewer than 15 prior games. Select games where the predicted winner had at least 60% probability. This exploratory filter is separate from the project's minimum accuracy requirement for publishing a model.

| League | All games | Selected | Coverage | Selected 2025–26 | Selected 2026–27 |
| --- | ---: | ---: | ---: | ---: | ---: |
| NHL | 1,042 / 1,847 (56.4%) | 398 / 611 (65.1%) | 33.1% | 268 / 428 (62.6%) | 130 / 183 (71.0%) |
| WHL | 721 / 1,128 (63.9%) | 480 / 699 (68.7%) | 62.0% | 375 / 512 (73.2%) | 105 / 187 (56.1%) |

In the earlier 12 seasons the same filter got 66.7% of 5,112 NHL games and 70.5% of 5,320 WHL games correct. The current WHL drop deserves attention. Selected winners averaged 68.1% predicted probability and won only 56.1% of the time. Keep this model offline and test frozen pregame probabilities on future games before considering a change. Test starting-goalie availability only with information timestamped before the forecast.

## Data and reproduction

The research copy contains 23,377 NHL games and 14,520 WHL games. Older NHL games use paired [NHL team summaries](https://www.nhl.com/stats/teams) with one goal credited to the shootout winner. The 2021–22 and 2022–23 imports additionally validate all 32 teams' 82 games against GameCenter, power play and faceoff reports. For [game 2021020224](https://www.nhl.com/scores/htmlreports/20212022/FS020224.HTM), the two team denominators differed. The official period totals agree on 52 and preserve both teams' win counts.

HockeyTech supplied 149 additional verified WHL finals for 2025–26 and 18 for 2026–27. Two ambiguous same-day WHL games from February 2017 were excluded. Historical WHL fields can include neutral faceoff defaults. Archived results can include later corrections. These offline tests use chronological reconstruction and do not prove live performance. No production records, model pointers or publishing criteria changed.

Use the backend environment with database and provider access. Keep the private snapshot outside Git. The exporter reads the current database and providers, so later corrections or further backfills can change the baseline. Reuse the same input CSVs to reproduce a frozen run.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
data="$HOME/.local/share/sportpredictor/hockey-research"
python -m scripts.hockey_history_data "$data" --until 2026-12-15
python -m scripts.compare_hockey_history "$data" --league nhl
python -m scripts.compare_hockey_history "$data" --league whl
```

The comparison writes one row per game to the league's picks and long-replay CSVs. All estimates are home-win probabilities. The current and expanded V3 files refer to the two windows in the head-to-head table. All fitting happens in memory.
