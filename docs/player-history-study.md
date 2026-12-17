# Player history study

The private backfill starts with 6,763 missing final boxes from July 2023 through December 14, 2026. It expects 4,471 NHL and 2,624 WHL games in the frozen schedule including previously collected boxes. Later finals remain the responsibility of the live worker. Check actual coverage and rejected games in the reports.

## Sources, scheduling and recovery

The archive uses NHL GameCenter box scores and WHL HockeyTech game summaries. Historical imports match league, date, game ID, teams and final score and require an explicit starter on each side. New records contain public roster identities, assists, goals, goalie saves and shots. No credentials leave the application container. The research is private. Credit NHL, HockeyTech and [MoneyPuck.com](https://moneypuck.com/data.htm) for the underlying V4 data.

On Docker Ubuntu the `sportpredictor-history.timer` invokes the historical worker between live checks. It shares the provider cooldowns and exclusive lock with V4, starts away from live timer boundaries and limits a run to 18 games per league with one second between requests. Newest missing games come first. Requests stop for the affected provider on throttling, honor Retry-After and persist a cooldown. Access denials pause that league's backfill for manual investigation. Three invalid responses for one game quarantine it. Investigate missing games and failures before interpreting coverage. The worker skips existing files and never changes old forecasts. Stop the history timer to pause. Restart it to resume. A completion marker prevents more imports once every expected game is present.

Run `systemctl list-timers 'sportpredictor*'` and check the corresponding services. The history release uses `~/.local/share/sportpredictor/history-worker/current` and the forecast release uses `~/.local/share/sportpredictor/v4-worker/current`. Each has COMMIT and BRANCH. The replay runs in the pinned API dependency image without network access. Repoint a release symlink to a verified prior release for rollback. The daily root on both hosts is `~/.local/share/sportpredictor/v4/daily/20261214`.

- `history/latest.json` shows remaining counts and failures. Backfilled boxes live in `history/{league}`. The original live collection stays in `players/{league}`.
- `sportpredictor-player-study.timer` runs at minutes 12 and 42 UTC while backfilling. Read `player-study/{league}/latest.json` for coverage, paired scores and data digests. Each replay preserves content-addressed inputs and reports. The normal six-hour devbox backup includes these files. A final successful run after the archive is complete stops further work.
- `player-trial` contains first pregame adjustments from real timestamped lineup observations. Read `leagues.<league>.player_trial` in the daily summary. These forecasts stay separate from the original 100-game study and cannot replace published picks.

## Roster experiments

A player must be compared to a team's previous eight complete lineups in the same season. Each skater's contribution is weighted by today's presence minus his recent dressing rate. Scoring uses goals plus half of assists. The defensive proxy uses team shots conceded in games when a skater dressed. It cannot isolate individual defensive ability or time on ice. Both estimates regress toward neutral for limited history. The goalie component estimates saves over 30 shots relative to the last eight starters. Use at most 50 prior skater games or 35 prior goalie appearances in the last 365 days. Finish every snapshot for a date before applying any results from that date.

The initial exploratory coefficients on the V4 log odds are 0.30 for attack, 0.03 for shot suppression and 0.50 for goalie strength. The archive study tests each group on the same games. It separately estimates regularized nonnegative offsets after at least 400 eligible games spanning both 2023–24 and 2024–25 and 100 games from 2025–26 onward. Fit only on those earlier two seasons. Repeated reports on the later seasons remain exploratory. Coverage and fitted estimates will change while data arrive. The fitted weights are never installed automatically.

Final rosters are retrospective proxies only. They can reflect changes invisible at prediction time. For prospective issuance require the same pregame observation as the original lineup study, both starters explicitly marked, known active skaters, earlier dated player boxes already downloaded, and a timestamp strictly before the scheduled game. Old forecasts stay immutable.

## NHL rotation replay

Using the frozen V4 archive, fit a separate starter ranker before each test season from previous starts, rest, workload, experience and save history. Normalize over available candidates. A new starter outside the candidate list counts as a miss when the team has candidate history. Score only when an actual starter and prior candidates are available. The winner experiment uses controlled logistic models trained on prior seasons starting in 2010 with identical team, form and expected goal inputs. These are distinct from the private V4 blend.

| Measure | Existing rotation | Learned rotation |
| --- | ---: | ---: |
| Correct starters in development | 15,879 / 24,270 | 16,043 / 24,270 |
| Correct starters in the last two evaluation seasons | 2,273 / 3,615 | 2,353 / 3,615 |
| Correct NHL winners in the same evaluation seasons | 1,056 / 1,847 | 1,059 / 1,847 |

The learned rotation improved starter picks by 81 in 2025–26 and lost one in 2026–27 through December 14. The paired weekly 95% interval for the change in winner accuracy was −0.16 to +0.54 percentage points. Omitting the goalie term gave 1,066 correct winners. Giving the model the eventual starter when available gave 1,072. This last result depends on hindsight and cannot justify deployment.

A separate experiment calibrated the confirmed starter adjustment against the frozen V4 blend using only games with both eventual starters in their respective prior rotations. Fitting log loss on 11,357 development games gave a factor of 0.2383185 per expected save versus rotation. On 1,708 later games it moved from 979 to 981 correct, with log loss changing from 0.67352 to 0.67290 and Brier score from 0.24051 to 0.24022. The paired 95% accuracy interval spans −0.76 to +0.99 percentage points. It lost 14 picks on the development games. This is a probability experiment requiring genuine pregame confirmation. The original V4 model and release thresholds remain unchanged.

## Reproduction

Run in the backend environment on a private research copy. The goalie destination must be new. The automated player replay should be run only on the Home Lab or an isolated copy of the archive so backup checksums remain consistent.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$HOME/.local/share/sportpredictor/v4"
(cd "$root" && sha256sum --check --quiet manifest-20261216.sha256)
python -m scripts.goalie_replay "$root/models/20261214/nhl" "$root/research/rotation-replay"
```

## Shot difficulty experiment

The additional replay replaces prior save percentage with team expected goals against minus actual goals against on matched games. Use only validated MoneyPuck.com games with one goalie facing shots for that team and exact agreement with the NHL goalie on date, shots faced and goals allowed. This excludes split appearances and many empty-net situations. The team-level measure is an approximation. The match produced 35,329 usable team appearances. Weight by projected rotation and update only after each date. Use up to 50 matched games from the prior 365 days with a 400-shot prior toward zero goals saved above expectation.

Against the same controlled logistic model, the change yielded 7,320 versus 7,305 correct in development, and 1,061 versus 1,056 across 1,847 later games. The paired weekly interval for the latter difference was −0.31 to +0.85 percentage points. Log loss improved from 0.67397 to 0.67362 overall but worsened in the partial 2026–27 season. Using both goalie terms yielded only 1,054 correct. Keep this as an offline experiment. Reproduce with `python -m scripts.goalie_quality "$root" "$root/research/quality-replay"` using the verified private archive.
