# Home Lab hockey reads

Run check.py on the web host. The four-minute systemd timer warms the exact anonymous requests made by the Home Lab overview, results, team and reports views. Check failures with journalctl -u sportpredictor-league-data.service. An empty prediction history is valid for an unpublished model. A league without both an upcoming slate and recent scores fails the check.

GET responses opt in using X-Data-As-Of. Only anonymous reads of league data are eligible. A live response can be reused by the web proxy for five seconds. During a failed read, X-Data-Source of saved indicates a process snapshot. X-League-Cache of STALE indicates the proxy returned a previous successful response after a connection failure. Use the original timestamp to display its age. Schedule and game responses expire after 15 minutes of failure, other eligible responses after six hours. Nothing caches write requests or health checks.

Cache keys include the full query string. Cold, evicted and expired requests may still fail. Browser and API restarts can discard in-memory data. Recreating the proxy clears its container cache. Run the check after deployment. No schema change is required.

The timer writes an atomic snapshot of each verified live response under data/reports/.league-data-v1 on the host. The API reads that directory through the reports mount only when a matching in-memory fallback is unavailable. It checks the exact path, query, original age and response contents again. Unfiltered overview responses missing both games and finals, or empty first pages of results, cannot displace a verified snapshot. Filtered queries never use these files. The timer fails for saved responses and cannot extend their lifetime.

To check without writing, run python3 backend/ops/league-data/check.py from the deployment root. To populate the files after deployment, start sportpredictor-league-data.service. Stop the timer and move the .league-data-v1 directory outside the mount to disable disk recovery. Change the directory version on both sides for incompatible response schemas.
