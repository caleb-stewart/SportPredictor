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

Start at the December 20, 2026 18:00 UTC slate. Use the existing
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
