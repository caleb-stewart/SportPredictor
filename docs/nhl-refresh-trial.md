# Does a second NHL forecast before puck drop improve on the first?

## Protocol fixed before new games

V4.1 skips early forecasts if either team's own preceding game is
unresolved. Other teams may still be playing, and the daily
[MoneyPuck.com](https://moneypuck.com/data.htm) refresh may not yet
have arrived. The historical replay has both advantages. Preserve the
first website selection. Independently recompute the same frozen
V4.1 model with the latest complete earlier game dates. Compare
the first pick, the refresh, the first pick with a confirmed-goalie
correction and the refreshed forecast with the same correction.
The refreshed forecast is the primary comparison.

Start at the December 20, 2026 13:00 UTC slate. Use the existing
goalie coefficient fitted on earlier seasons and only the Home Lab's
timestamped NHL player-trial observations. Require matching game,
teams, prior V4, scheduled start, observation and issue times.
Capture within 60 minutes of the scheduled start once a goalie
correction is present. With 20 minutes or less left, allow the
uncorrected version as a fallback. Never issue with under ten minutes
remaining. Record missing evidence, unresolved earlier results and
fallbacks separately. Count every verified final in accuracy even
when the record is missing. Compare Brier scores on matched receipts.
Do not overwrite existing records, relabel simulations as live or
write to the public API. The worker must make no provider requests.

## Operation

Deploy a clean archive of core, db, schemas, scripts, services and ops/v4 under
~/.local/share/sportpredictor/refresh-worker/COMMIT on the Home Lab.
Reuse the preview worker IMAGE and frozen nhl-spec.json. Repoint
current and install both sportpredictor-nhl-refresh units. The
container has no network and read-only model and daily inputs. Only
the private nhl-refresh-trial directory accepts writes. Run
ops/v4/refresh-trial.sh --probe to check computation for the next
24 hours without issuing or grading any picks. Start the service,
inspect its latest.json, then enable the timer. Stopping the timer
leaves the website and all other model trials unchanged.

The latest daily NHL snapshot must be at most 30 minutes old.
When an earlier final is unresolved, skip the recalculation and
retain the first forecast at the fallback deadline. The trial stores
the original and updated schedule checksums, component probabilities,
source file hashes, issue times, and the goalie receipt digest when
used. Provider coverage is monitored through no_goalie, no_refresh
and missing. Missing records count as misses and never receive a
retrospective prediction. This cohort ends July 1, 2027.

The first read-only check at 09:40 UTC recomputed eight games and
revealed an earlier ninth fixture at 13:00 UTC. Before any first
forecast window opened, move the planned 18:00 UTC start to 13:00 UTC
to include that game. No results or trial receipts existed at the time.
