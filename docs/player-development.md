# Player development and lineup forecasts

## Decision

Keep production unchanged. Compare forecasts on new games in the private V4 worker. The primary new WHL comparison uses age and recent lineups. The NHL defensive-event adjustment is exploratory. Preserve controls without age for both leagues. Collect at least 100 new paired games per league for a first review, then review results across seasons before any deployment decision. No study promotes a model.

## What the pilot measured

The 2025–26 and partial 2026–27 results through December 14 have been examined before. The archived V4 game probabilities and [skater study](skater-value-study.md) eligibility rules are fixed. There are 989 WHL and 1,629 NHL eligible games. On 16 WHL games the rolling projection lacked usable recent boxes and retained V4.

| Winners on the same games | WHL | NHL |
| --- | ---: | ---: |
| V4 | 626 | 926 |
| Adjust prior scoring for opponents | 624 | 925 |
| Team shots allowed with skater in lineup | 625 | 925 |
| Prior blocks and takeaways | unavailable | 931 |
| Age effect on opening roster | 623 | 926 |
| All opening adjustments | 623 | 922 |
| Rolling lineup without age | 632 | 931 |
| Rolling lineup with age | 632 | 930 |
| Rolling lineup with age, opposition and defense | 632 | 927 |

WHL rolling forecasts with age gained one winner in 2025–26 and five in the partial 2026–27 season. Log loss improved from 0.62998 to 0.62768 and Brier score from 0.22140 to 0.22047. The paired weekly 95% accuracy interval spans −0.73 to +1.99 percentage points. The version without age gives essentially the same results. NHL rolling forecasts with age gained four winners but log loss worsened from 0.67432 to 0.67490. NHL defensive events lost one winner in 2025–26 and gained six in the partial season. The interval spans −0.36 to +0.93 points. These intervals resample weeks and do not correct for multiple comparisons.

The pilot used 2,594 eligible WHL and 4,042 NHL game boxes. Another 42 failed checks, and 417 early NHL boxes had yet to arrive. Two NHL player-seasons with excess appearances were omitted from the new individual priors. The final replay is a coverage check. It cannot provide independent evidence on unseen games.

## Inputs and timing

Official statistics provided by [Western Hockey League](https://leaguestat.com), powered by [HockeyTech](https://hockeytech.com). NHL inputs include [NHL skater reports](https://www.nhl.com/stats/skaters?report=bios), NHL GameCenter and [MoneyPuck.com](https://moneypuck.com/data.htm). Private research only.

- The Home Lab collector `scripts/development_source.py` runs as the service user. It requests 2021–22 through 2025–26 summaries and three NHL seasons of events. Each normalized page contains player ID, games and either birth year, goals and assists, or blocks and takeaways. Names, full dates of birth and credentials stay out of this cache. On a repeat run the collector verifies and reuses saved pages. Requests share the provider cooldowns and worker lock. An error stops collection.
- For each target season, regress goals plus half-assists per appearance on prior scoring rate and games played, with and without age bands. Age is season start year minus birth year. Both models require ten appearances in each of two consecutive completed seasons for fitting. Predictions only require prior appearances. Two-year eligibility selects returning players for the individual diagnostic. In 975 WHL player-season tests, mean absolute error fell from 0.12760 to 0.12545. In 1,959 NHL tests it fell from 0.08246 to 0.08214.
- Adjust scoring in the last 36 scheduled games by how many goals opponents allowed in other matchups at the same home or away designation. Shrink toward the league mean with 15 games and limit the multiplier to 0.7–1.3. Estimate defensive contributions by regressing opponent-adjusted team shot suppression on who dressed, centering within team. This is a team proxy with no ice-time attribution. WHL blocked-shot totals in the checked report were all zero. For NHL also test prior blocks plus takeaways per game relative to the league, with 20 games of shrinkage.
- The opening test compares the last eight and first three team games and uses the previous study's decay. The rolling test estimates the next lineup from the previous eight scheduled games or available season to date, requiring at least three games and at most two missing boxes with at least two valid. Blend the prior projection with current scoring using 25 prior appearances. Skaters without a projection receive a newcomer average from earlier years. Update only after the date is complete. Fit regularized log-odds adjustments to V4 from at least 400 eligible games in earlier seasons. Use 0.30 for the scoring scale and 0.03 for shot and event scales, with fitted multipliers between zero and three.

## Reproduction and future evidence

Run in the backend environment after verifying the private backup.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$HOME/.local/share/sportpredictor/v4"
(cd "$root" && sha256sum --check --quiet manifest-20261216.sha256)
python -m scripts.development_replay "$root" "$root/research/development-copy" \
  --inputs "$root/daily/20261214/development/pilot/inputs.json"
```

The Home Lab command `ops/v4/offseason.sh development pilot` reproduces the pinned pilot. The player study runs the final replay on completion. Each produces hashed source lists, predictions, a report and two private model specifications in its own directory. The live research worker verifies the pinned pilot specification digests. A rerun on more history never silently changes the trial.

Read `leagues.<league>.development_trial` in the private daily summary. Append-only picks in `development-trial` require an existing V4 forecast, earlier completed results, archived earlier boxes, a matching fixture and an issuance timestamp before puck drop. Only the current season is eligible. Compare on settled matching games, excluding changed starts and preserving pending picks separately. The timer, backup and rollback process are described in [V4 operations](v4-operations.md).

## Two disjoint review blocks

Inspect `review.blocks` on each development comparison and the NHL [schedule-strength trial](schedule-strength.md). The first 100 eligible settled games are frozen in scheduled-start order, with game ID as the tie breaker. The next 100 use distinct games. A late final can enter the next block. Find the immutable records under the trial's `reviews` directory. The first block is available while the status still reads `collecting` for the second. `recheck_results` means a frozen result or its supporting records changed. Inspect before relying on those scores. `ready_for_review` records only that two blocks are available. The games are disjoint but can involve the same teams and correlated outcomes.

Compare accuracy, gained and lost winners, total disagreements, log loss and Brier score. Weekly intervals appear with at least eight calendar weeks of data. Both models can agree on most games, so 100 games may contain very little evidence about their differences. No review action changes the production model. V4 and each variant receive scores on exactly the same games. The WHL `vs_app` section also groups earlier app records by model version. It requires matching fixtures and capture before the scheduled start. The recorded winner determines accuracy even if the app probability rounded to 50%. Games without a matching app receipt remain in `missing_app` and the V4 comparison only.
