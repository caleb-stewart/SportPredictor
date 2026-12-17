# Home advantage, returning skaters and prior-season strength

Keep the private V4 reference at 50% carryover. None of the three changes consistently improved winner picks across periods and probability scores. This study has no path to change public forecasts. All results here use the pilot snapshot, which is incomplete for skater history.

## Data eligibility

The archive spans 2007–08 through December 14, 2026. Sources include WHL HockeyTech, NHL GameCenter and [MoneyPuck.com](https://moneypuck.com/data.htm). The replay checks the frozen input hashes, compares the cleaned schedules with the training bundles and reproduces 8,184 WHL and 14,047 NHL reference probabilities within 1e-10. It fits the reference model separately before each season beginning in 2015–16, using only earlier seasons. The same fitted model scores the alternate pregame team ratings. Form, expected goals, goalie and other unrelated features stay fixed.

- 14,520 WHL and 23,377 NHL games passed schedule checks. Omit WHL games 1013630 and 1014206 because a team appeared twice on February 8, 2017 with ambiguous order. Do not use game IDs to infer which happened first.
- WHL games 1015331, 1017908 and 1019338 have recorded power-play rates above 100%. Skipping their paired power-play and faceoff updates and retraining changed the recent WHL result from 717 to 716 correct. Leave the underlying records intact. Some early WHL faceoff values appear to be defaults.
- Of 2,030 WHL and 2,109 NHL player boxes available, 2,002 and 2,100 respectively qualified for this study. The first failed checks were lineup validity (10 WHL), goalie shots exceeding opposing team shots (17 WHL, 7 NHL) or goal totals (1 WHL, 2 NHL). Allow a possible shootout deciding goal. Keep rejected boxes for review. These checks affect roster inputs only.
- Across accepted boxes, no same-day double appearances or conflicting normalized last names were found for 1,206 WHL and 1,079 NHL skater IDs. This audit cannot detect every identity error. Names never affect historical picks. Historical lineups describe earlier appearances and cannot establish pregame availability for a target game.

## Tests and results

For home advantage, estimate the difference between actual and predicted home wins over the preceding 365 days. Apply a regularized log-odds adjustment with prior information equivalent to 400 even games. Update only after a date is complete. Through December 14 in 2024, 2025 and 2026, WHL home win rates were 59.2%, 52.3% and 51.2%. This does not establish a permanent decline. Of 46 strong home picks (at least 70%) in the latest period, 27 won (58.7%). The adjustment reduced their mean forecast from 75.5% to 74.9%, leaving most of the gap unexplained.

For roster turnover, require at least six valid boxes from the prior season's last eight games and two from the new season's first three for the same team ID. Beginning in game four, measure the share of opening skater appearances by players who appeared in at least half of those valid prior games. Keep this share fixed. Missing coverage leaves a team's inherited weight unchanged. For 2026–27 the average returning share was 49.2% across 23 of 23 WHL teams and 65.3% across 31 of 32 NHL teams.

Each alternative starts from the same V4 year-end Elo, goal and shot ratings. Apply a fraction of those ratings and update current-season strength after each team game. Faster decay halves only the inherited part every 10 or 20 games. Direct turnover multiplies 50% by returning share. Relative turnover adds half the difference from the previous season's league mean to 50%, requiring at least ten prior teams.

Correct winners from 2025–26 and 2026–27 through December 14, 2026 follow. These games have been examined before, so use them for exploration only.

| Method | WHL / 1,128 | NHL / 1,847 |
| --- | ---: | ---: |
| V4 reference (50%) | 717 | 1,052 |
| Rolling home advantage | 712 | 1,038 |
| Direct turnover | 701 | 1,053 |
| Relative turnover | 717 | 1,052 |
| Reset | 697 | 1,048 |
| 25% carryover | 710 | 1,049 |
| 75% carryover | 726 | 1,053 |
| 10-game half-life | 698 | 1,050 |
| 20-game half-life | 702 | 1,053 |
| Home adjustment, direct turnover and 10-game half-life | 705 | 1,046 |

When both sides had eligible rosters, direct turnover moved WHL picks from 626 to 611 of 989 and NHL picks from 926 to 928 of 1,629. Relative turnover gave 626 and 925. Coverage can change after the [player backfill](player-history-study.md).

WHL 75% carryover gained nine picks but lost eleven in the earlier 7,056 games. Its recent paired weekly 95% interval for the accuracy change spans −0.09 to +1.82 percentage points. Log loss worsened from 0.63099 to 0.63238 and Brier score from 0.22167 to 0.22224. The interval covers one comparison and does not correct for testing multiple alternatives. Require genuinely new pregame evidence before reconsidering that change.

## Reproduction

Use the private backup in the backend environment with a new output directory.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$HOME/.local/share/sportpredictor/v4"
(cd "$root" && sha256sum --check --quiet manifest-20261216.sha256)
python -m scripts.offseason_replay "$root" "$root/research/reproduce-pilot" \
    --inputs "$root/daily/20261214/offseason/pilot/inputs.json"
```

The pinned input list ignores subsequent downloads and fails on missing or changed pilot files. On the Home Lab, `ops/v4/offseason.sh pilot` uses the staged pilot list. After history completion, the player study invokes the same script without arguments to evaluate the full archive once. Both jobs run offline with read-only inputs. Results in `daily/20261214/offseason/{pilot,final}` include checksums, per-game predictions, release commit and aggregate scores. The private backup includes both directories. Reruns on additional historical boxes test coverage sensitivity and cannot supply independent future games.
