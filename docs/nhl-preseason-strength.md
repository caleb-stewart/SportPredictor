# Adding team expectations before the first faceoff

## Forecast plan

A team can change coaches, players and expected roles in the summer.
Compare existing NHL forecasts with the point totals published before
the season. Use the point number alone. No final standings, prior-year
columns, current odds or season-end statistics enter a prediction.
This is retrospective research. We lack local observation times.

Sources collected December 20, 2026 include the
[Sports Betting Dime retrospective tables](https://www.sportsbettingdime.com/nhl/futures/regular-season-points-over-under-odds/past-seasons/)
for 2018, 2019, 2020, 2021 and 2023 season starts, [theScore for 2022](https://www.thescore.com/nhl/news/2414925/2022-23-nhl-odds-opening-point-totals),
[Covers for 2024](https://www.covers.com/nhl/team-point-totals-odds-bets)
and [2025](https://www.covers.com/nhl/team-point-totals-odds-bets-2025),
and [Gambling911 for 2026](https://gambling911.com/point-totals-for-all-32-nhl-teams-2026-2027).
Use the second book in 2018 and 2019 (a missing first-book quote
in 2019) and otherwise the first team table. Use the original season
length including 82 for 2019, 56 for 2020 and 84 for 2026. For 2020,
skip January 13 games because the archived table's as-of date is that
day. On unavailable dates retain the reference. Use the [earlier
evaluation inputs](nhl-evidence-audit.md) including
[MoneyPuck.com](https://moneypuck.com/data.htm).

For an independent prior use home log odds of 0.16 plus twice the
difference in expected standing points per scheduled game. Compare
the prior alone and log-odds blends that start with 25%, 50% or 75%
prior weight and decay with a 25-game half-life. Also test 50% with
a 50-game half-life. To estimate an offset from older seasons fit
regularized corrections using the prior, its difference from the
reference and interaction with games played. No later games may inform
the forecasts. Compare each approach on V4.1 and on the 14-model
combination separately. Count all regular season outcomes.

Select separately on 2018–21 with both probability scores improved,
at least as many correct decisions, then most correct and lowest log
loss. Report 2022–24 and the recent 1,878 games through December 18,
including individual seasons, paired weekly intervals, changes on
unanimous decisions and the effect by stage of season. Use the same
methods for both reference forecasts. Do not change production based
on partial-season results.

## Results on December 20

10,342 of the 10,347 games had available priors. Five fell on the
publication date and retained their baseline. The screen selected
25% with V4.1 and 50% with fourteen inputs, each fading over 25 games.

| Method | V4.1 screen / check / recent | Fourteen screen / check / recent |
|---|---:|---:|
| Existing | 2,726 / 2,396 / 1,077 | 2,729 / 2,393 / 1,093 |
| Prior alone | 2,637 / 2,337 / 1,019 | 2,637 / 2,337 / 1,019 |
| 25% | 2,742 / 2,388 / 1,079 | 2,743 / 2,377 / 1,084 |
| 50% | 2,736 / 2,388 / 1,069 | 2,746 / 2,381 / 1,078 |
| 75% | 2,738 / 2,379 / 1,058 | 2,725 / 2,369 / 1,066 |
| 50% slow | 2,737 / 2,387 / 1,058 | 2,731 / 2,378 / 1,065 |
| Learned | 2,724 / 2,387 / 1,068 | 2,728 / 2,385 / 1,073 |

The selected V4.1 adjustment gained six last season and lost four
this season. The net change was +0.11 percentage points, simultaneous
weekly 95% interval −2.27 to +2.48. Among consensus games it lost
one correct decision without fixing any. The selected 14-model
adjustment lost six early, nine in midseason, and broke even beyond
50 games. No promotion. Run python -m scripts.nhl_preseason_strength
with the V4 root and an unused destination. The original dated tables
are identified by digest in research/preseason/source. Use alt25.html
for 2025 because that article's last modification predates the season.
