# Pregame experiments in the NHL and WHL

## Plan frozen before fitting, December 17, 2026

Keep the private V4 picks, Elo trial, season models and published app untouched. Use the same regular-season games and report both wins and losses when a pick changes. These are exploratory replays. Previous studies have already inspected the evaluation years.

1. Check for a missing comparison near two minutes before the scheduled start. Use only games with saved picks, respect provider cooldowns, and keep the first valid observations and forecasts. An unknown starter stays unknown. Count incremental coverage separately.
2. Compare V4 with an adjustment for projected skater production, shared lineup experience, goalie form and workload. Use earlier games only, compute a full date of predictions before updating state, and shrink small samples. Keep actual game rosters out of historical forecasts. Separately track confirmed starters and availability through the existing timestamped comparison.
3. Train a separate regularized adjustment using games where the original V4 home probability is 45–55% inclusive. Score all games with V4 outside that range. Compare against the same inputs trained on all eligible games, a team-only close model, the player adjustment alone and unchanged V4. Report the close subset separately. The cutoff was motivated by earlier studies. Keep it fixed.
4. Measure accuracy, calibration and coverage at fixed favorite probabilities of 55%, 60% and 70%, including the complementary low-confidence games. Show all games first. Use 60% as the primary selection threshold. Always include the counts, and split by season. No thresholds are optimized on the replays.

Use the box archive from 2021–22. Start effect fitting in 2022–23 after a warm-up season. Refit before 2025–26 and 2026–27 on earlier seasons, then freeze a separate prospective model through December 14, 2026. Report unscreened results including failures. Track two consecutive 100-game checkpoints for operational review, plus the count of changed picks. No automatic promotion. Require fresh gains in winner accuracy and probability quality before considering a switch.

## Replay findings

The comparison uses regular-season results through December 14, 2026. The evaluation covers 2025–26 and the partial 2026–27 season. All seven changes use the same eligible set within each league. All-game totals include unchanged V4 picks at the start of the season and when player data are insufficient. There were 1,669 eligible NHL and 995 eligible WHL games. The separate close sample contains 665 NHL and 236 WHL games including fallbacks.

| Adjustment to V4 | NHL correct / 1,847 | NHL close / 665 | WHL correct / 1,128 | WHL close / 236 |
| --- | ---: | ---: | ---: | ---: |
| Unchanged | 1,052 | 348 | 717 | 123 |
| Skaters | 1,058 | 354 | 720 | 126 |
| Goalies | 1,049 | 345 | 711 | 117 |
| All players | 1,057 | 353 | 720 | 126 |
| Team and player inputs | 1,045 | 342 | 719 | 124 |
| Team inputs trained on close games | 1,041 | 337 | 716 | 122 |
| Player inputs trained on close games | 1,048 | 344 | 718 | 124 |
| Both trained on close games | 1,042 | 338 | 718 | 124 |

The skater adjustment gained 22 and lost 16 NHL games. In the WHL it gained 13 and lost 10. The simultaneous weekly 95% ranges for the change in accuracy are −1.08 to +1.73 percentage points in the NHL and −0.95 to +1.48 in the WHL. Log loss worsened from 0.67424 to 0.67438 in the NHL and improved from 0.63099 to 0.63008 in the WHL. None of these comparisons warrants a model change.

A secondary check applies the same skater changes in log odds to the previous private challengers. The slow Elo support-vector machine went from 1,065 to 1,067 NHL winners, gaining five in 2025–26 but losing three in the partial next season. The WHL season model went from 727 to 722. These combinations are retrospective diagnostics only. The follow-up report names its reference explicitly in the secondary object and uses the generic v4 column for that reference within that object.

## Confidence

At a fixed 60% threshold, private V4 selected 633 NHL games and got 405 right (63.98%, covering 34.27% of games). Below the cutoff it got 647 of 1,214 right (53.29%). WHL V4 got 471 of 683 selected games right (68.96%, covering 60.55%) and 246 of 445 below the cutoff (55.28%). Selection changes which games are counted. It does not improve any forecast by itself.

The apparent benefit changes across seasons. The partial WHL season had 96 of 169 selected games right (56.80%) against 99 of 177 below the cutoff (55.93%). The difference was 0.87 percentage points, with a weekly 95% range of −5.98 to +8.29. Actual accuracy fell 10.96 points below average predicted confidence, with a range of −17.93 to −4.29. Keep labels private. This is the private V4 replay, separate from the published WHL V3 predictions.

The dashboard resamples the same calendar weeks for both selected and skipped games, recalculating each denominator for each of 5,000 draws. It uses the 2.5th and 97.5th percentiles for the two rates' difference and for observed minus expected success among the selected picks. It needs eight represented weeks per group and at least 4,900 usable draws. The confidence intervals are pointwise. They cannot address repeated inspection or guarantee future performance. The separate accuracy comparisons use the largest fluctuation across the seven methods in each league and period.

## Player features

We read 7,095 NHL and 4,120 WHL box files. The [earlier archive](earlier-player-seasons.md) and subsequent records have roster, player identity, scoring, shots and team checks. Invalid boxes leave gaps. Team histories reset each season. Both clubs need at least five complete boxes in the last eight scheduled games. Individual histories can cross a season boundary, up to 365 days. Earlier skater production uses up to 50 appearances. Goalie performance uses up to 35 appearances. The historical inputs never use a target game's final roster or goalie.

- Weight skaters by 0.8 raised to the number of more recent team games. Normalize to 18 slots. Scoring counts goals plus half of assists, centered at 0.30 and shrunk by 20 games. Depth removes the three largest weighted contributions. Shots conceded while dressed use 40 games of shrinkage. This is a team proxy without individual ice time.
- Measure the fraction of pairs from the most recent valid roster who also dressed together across prior games in the window. This does not establish that two players shared shifts.
- Weight prior starts by 0.9 per game and quarter the weight for a goalie who played the previous day. Estimate saves above a 90% rate per 30 shots with 400 prior shots and total shots faced over the last week.
- Fit the home-minus-away differences as a regularized logistic correction to the original V4 log odds. Training-only scaling and a normal prior with standard deviation 0.05 on each standardized coefficient and the intercept limit sensitivity to small samples.

## Home Lab and reproducibility

Private release `a89b3f65dc54e8d7bdef8f7223a171703960108a` keeps the ordinary ten-minute worker. A separate `sportpredictor-lineups.timer` checks local saved picks once a minute. It requests one additional pregame observation only when a comparison is missing, there is no recent capture within 90 seconds, the provider is available, and the game starts in 90–150 seconds. The reservation prevents duplicate attempts. The worker rechecks the current schedule and rejects games underway. Both timers share a lock and provider cooldowns. A late pass skips unrelated feeds and cannot replace the daily report. The next regular pass counts recovered comparisons. An already issued comparison lacking a goalie adjustment due to insufficient history is preserved.

The new pregame-trial files and the existing lineup study measure different questions. The former stores model predictions using prior games. The latter waits for explicitly marked starters. Final scores settle winner picks. Separate postgame starter verification may take longer, with an hour between attempts when the provider has not set the flags. Unknown players stay unknown. The [daily operating guide](v4-operations.md) covers backups and rollback. Disable and stop the additional timer and allow its service to finish before reverting to a release that predates the late mode.

For private projections, require the original V4 probability to reproduce and the scheduled fixture and both clubs' preceding results to match the saved schedule. Other clubs may have gained stats since issuance. Save both schedule digests, earlier box digest, player inputs, forecast bands and probabilities. The worker reads checksum-pinned weights from daily/20261214/pregame-study. It tracks results under the pregame_trial key in each league report. On a trusted local backup, --verify-inputs reconstructs all player inputs from original schedules and earlier boxes available at issuance, including the box count and digest. The independent dashboard audit checks the archived reports, schedules, pregame times, forecast calculations, original probabilities, starter markers and final outcomes. A scoreboard correction or a mismatched receipt needs investigation before using that snapshot.

Run the following on a verified private backup in the backend environment. Use a fresh output directory for a new replay. The dashboard reads the backed-up reports and does not contact a provider.

```bash
set -e
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$HOME/.local/share/sportpredictor/v4"
systemctl --user start sportpredictor-v4-backup.service
(cd "$root" && sha256sum --check --quiet manifest-20261216.sha256)
(cd "$root/daily/20261214/pregame-study" && sha256sum --check --quiet evidence.sha256)
python -m scripts.pregame_dashboard "$root" "$root/daily/20261214/pregame-study" hockey-pregame.html --live --verify-inputs
python -m scripts.pregame_replay "$root" "$root/research/pregame-$(date -u +%Y%m%dT%H%M%SZ)"
```

Official statistics provided by the [Western Hockey League](https://leaguestat.com), powered by [HockeyTech](https://hockeytech.com). NHL sources include NHL GameCenter and [MoneyPuck.com](https://moneypuck.com/data.htm). Keep detailed inputs and receipts private.
