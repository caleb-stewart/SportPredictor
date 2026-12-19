# Home Lab hockey reads

Run check.py on the web host. The four-minute systemd timer warms the exact anonymous requests made by the Home Lab overview, results, team and reports views. Check failures with journalctl -u sportpredictor-league-data.service. An empty prediction history is valid for an unpublished model. A league without both an upcoming slate and recent scores fails the check.

GET responses opt in using X-Data-As-Of. Only anonymous reads of league data are eligible. A live response can be reused by the web proxy for five seconds. During a failed read, X-Data-Source of saved indicates a process snapshot. X-League-Cache of STALE indicates the proxy returned a previous successful response after a connection failure. Use the original timestamp to display its age. Schedule and game responses expire after 15 minutes of failure, other eligible responses after six hours. Nothing caches write requests or health checks.

Cache keys include the full query string. Cold, evicted and expired requests may still fail. Browser and API restarts can discard in-memory data. Recreating the proxy clears its container cache. Run the check after deployment. No schema change is required.

The timer writes an atomic snapshot of each verified live response under data/reports/.league-data-v1 on the host. The API reads that directory through the reports mount only when a matching in-memory fallback is unavailable. It checks the exact path, query, original age and response contents again. Unfiltered overview responses missing both games and finals, or empty first pages of results, cannot displace a verified snapshot. Filtered queries never use these files. The timer fails for saved responses and cannot extend their lifetime.

To check without writing, run python3 backend/ops/league-data/check.py from the deployment root. To populate the files after deployment, start sportpredictor-league-data.service. Stop the timer and move the .league-data-v1 directory outside the mount to disable disk recovery. Change the directory version on both sides for incompatible response schemas.

## Change the website model

Run from ~/sportpredictor on the host. The release worker must already be generating the named candidate in data/reports/model-releases/nhl. Use a unique version per algorithm. The API reads the active file on replacement, so promotion does not need a restart or frontend rebuild.

    python3 backend/ops/league-data/model.py nhl status
    python3 backend/ops/league-data/model.py nhl check v4.1-adaptive-20261214
    python3 backend/ops/league-data/model.py nhl activate v4.1-adaptive-20261214
    python3 backend/ops/league-data/model.py nhl rollback

Activation validates the candidate, checks freshness, checks slate coverage and previous replay IDs, switches one relative symlink, verifies the website and refreshes disk snapshots. It restores the previous target on verification failure. The first rollback restores the original V4 previews and history. Keep both producers running while a rollback might be needed. Run status to see the active and previous selections.

The compressed JSON file is named VERSION.json.gz and contains schema 1, league, version, label, method, generated (UTC), picks and replays. Validate with services/model_release.py. Index both collections by provider game ID. Picks must be immutable, issued before puck drop with only earlier results, and match both teams and scheduled time. Historical simulations and pregame estimates remain distinct from the original K-based predictions and published grading totals. New response fields include active_model on the league, model_pick_count on the slate, model_pick on matchups and version and label on replay summaries. If a file is invalid or unavailable, the API can still serve scores and the original V4 feed.
