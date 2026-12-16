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
