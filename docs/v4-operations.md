# V4 daily operation and recovery

The private evaluation runs separately from the web application. The initial Home Lab release uses branch `feature/v4-daily-shadow`, commit `a94608c`. The user-facing WHL model remains active. The worker cannot publish or replace picks in the application. It reads a transaction marked read-only and writes to a private filesystem. See the [V4 study](v4-plan.md) for the baseline and model checks.

## What gets saved

- Push each cohesive code change to the project repository. Check `git status -sb`, `git rev-parse HEAD` and `git ls-remote origin refs/heads/feature/v4-daily-shadow` before releasing a clean commit. Git contains source, operations files, tests and documentation. Keep private data, models, forecasts and credentials outside Git.
- Both machines use `~/.local/share/sportpredictor/v4`. The original manifest covers the 1,100 frozen files. `shadow/20261214` contains the first pregame forecast per game. That file is never replaced. New forecasts include a schedule digest, training and feature cutoffs, input vector and model checksum.
- The worker stores timestamped pregame evidence under `daily/20261214/lineups`. NHL starters require bold markings in the official Club Playing Roster. WHL starters require HockeyTech's start flag. A listed player without a start marker is not a confirmed starter. A roster omission does not establish an injury. Lineups are for future research and cannot change a saved forecast.
- `daily/20261214/latest.json` and date-named summaries are updated in place. Retain content-addressed schedule and report history in the adjacent directories. Use the `schedule` and `digest` fields as filenames with a `.json.gz` extension. The hashes cover uncompressed JSON. `unresolved_prior` lists unusable earlier results. `additional_correct` compares V4 with the frozen ratings baseline on the same settled games. `selected` counts games with at least 60% confidence. Check the sample count before interpreting percentages.

## Timing and boundaries

The system timer on Docker Ubuntu runs at minutes 05, 15, 25, 35, 45 and 55 UTC. It catches up after downtime. The noon UTC boundary assigns late-night North American games to the previous day's slate. Forecasts advance ratings from confirmed earlier dates in this regular season while model weights stay frozen. A missing result for the previous two days defers affected teams. The original 13 forecasts remain in place. The next season needs a newly frozen study.

The worker checks lineup feeds only within 45 minutes before start. It records observations only if still pregame and stops after access denials or rate limits for the provider cooldown. NHL goalie updates use cached reports by game date. On days with new NHL forecasts, save matched expected-goal inputs from the [MoneyPuck.com](https://moneypuck.com/data.htm) team download and the file digest. The download is for private non-commercial study. Missing optional updates can leave older ratings in use. Warnings are recorded in the report. Credentials stay in the existing API container. Its export filters HockeyTech data to the required fields.

The devbox user timer pulls the private evidence every six hours at 02:32, 08:32, 14:32 and 20:32 UTC. It depends on the devbox user service manager, Home Lab connectivity and SSH access. The timer catches up when the user manager starts. The pull never deletes files. It verifies the original baseline and the server-generated list of immutable private evidence and saves each successful checksum list in `backups`. The replaceable latest report and operational cooldown files are outside that list. If verification fails, preserve both copies, check the last good checksum list and restore only damaged files from the verified copy.

## Checks

On Docker Ubuntu, check both the timer and the last service result. A successful oneshot service becomes inactive between runs.

```bash
systemctl list-timers sportpredictor-v4.timer
systemctl show sportpredictor-v4.service -p Result -p ExecMainStatus
cd ~/.local/share/sportpredictor
cat v4-worker/current/{COMMIT,BRANCH,IMAGE}
python3 -m json.tool v4/daily/20261214/latest.json
```

On the devbox, force a backup and verify it with the original archive.

```bash
systemctl --user start sportpredictor-v4-backup.service
cd ~/.local/share/sportpredictor/v4
sha256sum --check --quiet manifest-20261216.sha256
sha256sum --check --quiet "$(ls -1 backups/*.sha256 | sort | tail -1)"
```

## Release and rollback

Run backend tests and the frontend build. Stage `git archive HEAD ops/v4 scripts services core db schemas` under a fresh `v4-worker/releases/<full commit>` directory. Record the commit, branch and dependency image ID in COMMIT, BRANCH and IMAGE. Retain the image with a release-specific Docker tag. Use the staged script to validate the exported data and verify the model environment. Only load trusted, checksum-verified bundles.

The server's system units are installed from `ops/v4/sportpredictor-v4.{service,timer}`. The service runs as caleb. The devbox user units are `ops/v4/sportpredictor-v4-backup.{service,timer}` and the local executable is `~/.local/share/sportpredictor/v4-backup/backup.sh`. To pause the worker, stop its timer and allow the current run to finish. To roll back, repoint the server's `v4-worker/current` symlink to the last verified release and restore matching unit files. Reload systemd, run the service once, inspect the latest report and enable the timer again. For the first release, stopping the timer is sufficient. No schema migration, production model change or database restore is involved.

## Pregame lineup study

Use branch `feature/v4-lineup-impact` for this release. The worker keeps the initial V4 pick and creates at most one separate file per game under `daily/20261214/comparisons`. The file records the input times, earlier game IDs, starter IDs, missing regulars, reported absences, probabilities and original model checksum. If a team has no explicit starting goalie, an incomplete roster or fewer than five earlier games, skip the comparison. Use the newest matching snapshot with a maximum age of ten minutes. Never issue a comparison at or after the scheduled start.

The initial player archive contains 210 NHL and 122 WHL final box scores from November 15 through December 14, 2026. New scores must match the provider's game ID, date, teams and goals. Each run can retrieve four new finals per league. Rate limits honor Retry-After with a minimum half-hour pause. Denials trigger a day-long pause. Missing or malformed final boxes are deferred for six hours so other games can proceed. The `players` files, reports and comparisons are included in the verified backup. The weekly report importer needs the backend Python environment and pdftotext on the devbox.

The [NHL article](https://www.nhl.com/news/nhl-lineup-projections-2026-27-season) can supply same-day injury labels. The worker checks during pregame collection and caches successful checks per six-hour UTC window. Update the season link for the next study. For the [WHL weekly report](https://chl.ca/whl/whl-weekly-report/), the Home Lab received HTTP 403 from the index. Use the official PDF link with the following command from the devbox. It checks the report header and 23 teams, writes only normalized names by team and provenance, transfers the record and starts a backup. The same link is safe to submit twice.

```bash
ops/v4/import-whl.sh "$WHL_WEEKLY_PDF_URL"
```

A WHL label expires after seven days. A null `injury_report_date` in the league summary indicates no eligible report. Absence detection still runs. Only unique initial and surname matches in the same team history are linked. A dressed player takes precedence. A trade, suspension or healthy scratch can also explain an absence. No player gets an extra penalty for a report label.

The frozen trial uses up to 12 previous team games from strictly earlier dates. Missing regulars dressed in at least half of them. Allow one quarter of their goals plus half-weighted assists per team game, capped at 0.35 goals per side. The goalie comparison requires 30 previous shots each. Use save rates with a 400-shot prior at .900 relative to each team's start-weighted rotation over 30 shots, capped at ±0.35 goals per side. Each goal of difference shifts the log odds by 0.60. These are hypotheses for prospective evaluation. Keep the original predictions and do not tune the rules using evaluation games.

Read `leagues.<league>.lineup_trial` in the latest report. Each variant tracks its own paired game count, correct picks, original correct picks and summed change in Brier score. Divide by its game count for the average change. Negative favors the adjustment. Check pending and excluded games along with starter matches, changes and unknowns. Late switches remain in the evaluation. A shortage of eligible games or weak evidence should leave production unchanged.

## 100-game review

The `feature/lineup-100-game-review` worker checks both leagues on the existing ten-minute timer. Each league needs 100 distinct games with a confirmed final result and four probabilities saved before puck drop. The original V4 pick, the goalie adjustment, the skater adjustment and both adjustments must refer to the same game. Verify the original pick against its original timestamp, teams, model digest and probability. Exclude pending finals, tied scores, duplicate filenames, mismatched games and incomplete comparisons from the checkpoint. A late goalie change stays in the study. A newly final box without one explicit starter per side is retried after an hour for the separate starter audit.

Read progress on the Home Lab with the following command.

```bash
cd ~/.local/share/sportpredictor/v4/daily/20261214
python3 - <<'PY'
import json
from pathlib import Path
data = json.loads(Path("latest.json").read_text())
print(data["asof"], "both leagues ready", data["both_leagues_ready_for_review"])
for league, info in data["leagues"].items():
    review = info["lineup_review"]
    print(league, review["eligible"], "of", review["target"], review["status"])
    if "snapshot" in review:
        print(review["snapshot"], review["scores"])
PY
```

At the first run reaching 100, save the earliest 100 eligible games available in that run, ordered by scheduled UTC start then game ID. The private files `reviews/nhl-100.json` and `reviews/whl-100.json` are written once and backed up with the rest of the evidence. New games keep accumulating in the rolling report. If a later correction changes a frozen winner or invalidates a saved comparison, the status becomes `recheck_results` and the frozen file stays untouched.

Wait for both league statuses to read `ready_for_review` before considering a model change. Compare accuracy, picks gained and lost against V4, Brier score and log loss on each identical set. Lower Brier score and log loss are better. Check coverage and starter changes as well. One hundred games is a review point. It does not establish that an improvement will persist. No model is promoted automatically.

## Season model and live WHL comparisons

The `feature/paired-hockey-research` branch adds a private paired study alongside the original lineup study. It uses the same frozen V4 training archive and the same earlier-date cutoff as each original forecast. See [the season replay](season-replay.md) for the selection rule, evidence and reproduction steps. The first 13 V4 forecasts predated saved feature vectors. For still-future games in that batch, reconstruct inputs from the December 14 bundle and require agreement with the recorded V4 probability. Never create a forecast for a game that already started.

Read `leagues.<league>.season_trial` in `daily/20261214/latest.json`. The `season` directory contains the two checksum-pinned JSON models in `models`, pregame forecasts in `picks` and first observed active WHL ensemble picks in `app`. The export uses a read-only transaction, resolves internal team IDs to provider IDs and requires consistent ensemble probabilities and winners across records for the active version. A later app model or result does not replace a saved pregame comparison. The NHL currently has no published model.

The `vs_v4` section scores all matched finals. The `vs_app` section compares the published WHL pick with V4 and the season model on the same subset. The `lineups_vs_app` section further restricts that comparison to games with a valid combined goalie and skater adjustment. Read each denominator separately. Gained and lost count picks that differ from the named reference. Intervals use weekly paired resampling once there are at least eight weeks. Treat rolling reports as descriptive. This study cannot activate a model. The original lineup checkpoint and first forecasts remain unchanged.
