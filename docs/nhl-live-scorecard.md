# What reached the website before game time?

The private Home Lab scorecard compares the actual live NHL next-slate API response to the frozen V4.1 probability, version, issue time, features cutoff, scheduled time and team IDs. Every five minutes it retains the first exact match at least ten minutes before scheduled start. It rejects fallback responses, replays, previews, started games, mismatches and late observations. A scheduled time change invalidates the match. It measures availability on that route at observation time and cannot confirm what a particular browser rendered.

The file under v4/daily/20261214/nhl-live-scorecard/latest.json tracks three separate groups. All times below are UTC on December 19, 2026.

* private includes scheduled starts from midnight with the initial immutable V4.1 records.
* after_activation restricts the same measure to starts from 00:56:04.903532, when the Home Lab active release link switched to V4.1. This does not establish the API actually displayed each pick.
* observed_on_api begins with the 20:30 game, after enabling the monitor, and requires the matching API observation as well. Never populate it retroactively.

Include every verified regular-season final in its time window, treating absent or invalid forecasts as misses. Show unverified finals separately. Brier uses only covered games. The shortfall is the additional winners needed for 62% at the current denominator. A zero shortfall on a small sample does not establish reliability. Check pending_web for upcoming games still missing a matching observation in the final 10–70 minutes. API errors mark the summary and fail the service for that run. The independent website release, game ingestion and predictions continue unaffected.

Use a clean archived commit under ~/.local/share/sportpredictor/scorecard-worker on the Home Lab. Link current to that commit, install the two sportpredictor-nhl-scorecard units from ops/v4, start the service, verify its receipts and enable the timer. The worker uses a read-only database transaction and the local website. Disable its timer to stop it. The existing V4 backup includes immutable observations. This cohort ends July 1, 2027. A new version needs its own separate records and start date.

V4.1 includes NHL data and expected goals from [MoneyPuck.com](https://moneypuck.com/data.htm).
