# Starter evidence at two different pregame deadlines

## Plan

Study all 49 verified NHL regular season games from December 15 through
December 20 in the locked December 21 schedule. Retain even the dates
before confirmed player records started. Verify player, lineup and
comparison input hashes against the first post-install backup.
At ten minutes and at three minutes to start, apply only the signals
that pass the [late starter checks](nhl-late-starters.md). Three minutes
allows one minute to finish recording. Keep unadjusted forecasts on
all other games. Compare the constant goalie adjustment and the combined
skater and goalie adjustment applied to V4.1 and to the opportunity
replay, always using the same starting probability at both deadlines.

After fixing the forecasts, check reported starters against verified
postgame goalie boxes. Report coverage, identities, changes, fixes,
losses and probability scores. All historical inputs are timestamped
but the adjusted probabilities are retrospective simulations. No
promotion, deadline change or candidate selection from this sample.

## Results

| Archived deadline | Games covered / 49 | Starter IDs correct | V4.1 with goalie / both | Opportunity with goalie / both |
|---|---:|---:|---:|---:|
| Ten minutes | 7 | 14/14 | 28 / 28 | 30 / 30 |
| Three minutes | 27 | 54/54 | 28 / 27 | 30 / 29 |

V4.1 without any changes got 29 correct and opportunity got 31. At
either deadline the goalie shift changed a single correct pick to an
error for each starting model. With both adjustments at three minutes,
one error was fixed and three winners were lost. On opportunity,
Brier rose from 0.23466 to 0.23552 for the three-minute goalie rule and
0.23840 for the joint rule. All variants worsened log loss. A later
deadline increased verified information, but this sample offers no
case for a public change.

Reproduce via scripts.nhl_starter_deadlines with the private V4 root
and a new output directory. The first 49 games after the December 14
freeze use the pinned backup from 19:10 UTC on December 21. The ongoing
first game of December 21 was excluded from every historical comparison.
