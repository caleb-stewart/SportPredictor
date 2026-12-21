# NHL expanded pregame comparison

The private comparison starts on December 20 at 13:00 UTC. Include every
scheduled regular season NHL game through June 2027. Score the winner
including overtime and shootouts. Count a missing receipt as a miss for
every method. Separate finals still awaiting verification. Compare V4.1,
the nine-member rule, the [14-member rule](nhl-split-strategy.md), and its
[half-strength adjustment](nhl-evidence-audit.md) for opponent-adjusted
shot quality and all-venue special teams. Do not select by observed
coverage or promote on the strength of a retrospective screen.

The Home Lab uses a read-only league schedule. Every two minutes
sportpredictor-nhl-expanded.timer looks for eligible games 10–70 minutes
before the start. It independently reproduces the nine-member receipt
from archived evidence. Unanimous 14-member decisions necessarily agree
with the underlying nine and reuse the same timing adjustment. For split
votes the worker uses the original season's frozen 14 weights.
From 18 minutes before the start use the nine-member forecast if the
extra inputs are late, older than three calendar days, or invalid. If
the nine-member receipt is unavailable use the verified V4.1 receipt.
Never backdate a pick. When no valid baseline exists, count the miss.
The output lives in daily/20261214/nhl-expanded-trial and stays private.

The research host runs sportpredictor-expanded@prepare at 10:12 UTC
and retries at 11:12. It verifies backups, reads the NHL schedule, fits
the additional models on completed seasons, and checks the entire pinned
history before shipping an immutable daily input file. At 18:32 UTC
sportpredictor-expanded@feeds archives new [MoneyPuck.com](https://moneypuck.com/data.htm)
shots and [jjerlee events](https://huggingface.co/datasets/jjerlee/nhl-analytics).
The existing Home Lab team download now saves its matched MoneyPuck rows.
Preserve the original through December 18 and only add new dates. Bound
each feed to one attempt per UTC day and honor longer rate limit delays.
Keep compact, hashed inputs on both hosts. Partial source coverage is
listed in each packet. This live delay differs from historical replay.

The first nine games use confirmed results through December 19 and
supplementary boxes through December 18. On the pinned 2026–27 replay
the production calculation reproduced both expanded probabilities to
within 3e-16 on all 566 games. The four methods got 343, 346, 348 and
348 correct respectively. These are retrospective checks only.

To roll back, disable the new timers and restore the previous private
v4-worker/current symlink. The comparison has no website or database
writes. Keep all receipts and all archived weights.

Each scheduled private backup now runs scripts.nhl_expanded_verify alongside
the nine-member verifier. Compare the packet byte-for-byte with the
research host's original, check the archived source schedule and fixture
identities, then recalculate issued probabilities with the pinned weights
and original timestamps. The check does not rerun model training or
prove accuracy. Confirm coverage separately from the trial scorecard.

## December 21 alignment correction

Seven of nine games on December 20 used the original forecast as fallback.
The separate Elo study used optional data from its own later model run.
Its V4 prediction differed from the preview by up to 0.01368. All nine
baseline forecasts remain scored and the original receipts are unchanged.
Only two games supplied a full comparison. Keep the fallback count visible.

Starting with the December 21 game date, both trials require the new
nhl-aligned-elo receipt. Reconstruct the exact schedule by SHA-256 and
include only optional observations retrieved by the preview's issue time.
Verify every component, weight and history cutoff before computing Elo,
then bind the new timestamped result to that same preview. Reject new
inputs after the ordinary ten-minute cutoff. This worker cannot write
website data. Keep the original Elo study independent. Install the same
combination code on both trial workers and both backup verifiers.

The source refresh timer gets a second opportunity at 19:32 UTC in case
the 18:32 run is still inside a 24-hour cooldown. The one-attempt-per-day
limit still applies even after a failed request.

## December 21 event continuity

The expanded and opportunity trials use four discipline counts per
side. When verified completed games are missing from the primary
play-by-play download, use the
[SportsDataverse lite archive](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/nhl_pbp_lite)
during the next research preparation. Check metadata at most once
per UTC day. Skip unchanged downloads, check file size and SHA-256
and honor rate limits. Keep the compact counts and source hashes on
both hosts. Only include completed regular-season games from before
the forecast date, after matching IDs, teams, scores and dates.
The conversion uses a signed x coordinate of at least 25 for the
offensive zone, and adds the shootout winner's goal after tallying
successful fifth-period attempts. Use the same regulation minor
definition as the primary source.

The December 21 comparison matched all 4,600 discipline inputs on 575
overlapping games, including shootouts. The supplement added nine
games on December 20. Never replace primary observations. Any conflict
on overlapping counts disables the supplement. A separate preparation
probe reproduced the 14,078 historical offset rows and the 566 existing
rating rows. No existing forecast or dated input packet was rewritten.
The extra counts do not advance the separate detailed shot cutoff.
Status codes and retry times are now recorded for future feed failures.
Rollback by restoring the prior expanded-worker release on the research host.
