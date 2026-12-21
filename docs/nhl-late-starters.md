# Do confirmed late starters change the NHL decision?

## Plan before any eligible games

Keep the original [opportunity trial](nhl-opportunity-trial.md) and
its ten-minute deadline untouched. On December 21 the first game had
a verified player update just under five minutes before scheduled
start. Test a separate rule on every subsequent regular season game
beginning at 23:00 UTC December 21, 2026. Expect 759 games through the
end of this season. Never combine these results with the earlier trial
to claim more evidence. The first NHL game of December 21 is ineligible.

Require the previously recorded opportunity probability. Freeze a new
receipt between ten and two minutes before scheduled start using an
independent read-only check for no score and a pregame state. Require
the original reference, matching team IDs and times, corroborated goalie
starters from the archived roster and comparison, matching player model,
and the previous goalie calibration. The goalie effect is a shift in
log odds, applied to the opportunity forecast. Also report a secondary
variant with the two existing skater signals added, without double
counting the player model's goaltending feature. Never use the final
starting roster. Wait until the last four minutes before accepting the
unmodified opportunity forecast when no goalie estimate arrives.
Never issue after the deadline. Grade every verified final and count
missing receipts as errors. Report coverage, accuracy, changes and
Brier. Only consider a promotion after full-season review including
intervals, coverage and historical context. This remains private.

## Operations

This worker uses local reads only. No new requests to hockey providers.
Run the sportpredictor-nhl-late-starters timer on the Home Lab. Every
30 seconds check for a local opportunity packet in the pregame window.
Only query the schedule in that window when a pick is outstanding.
Use the earlier calibrated log-odds coefficient of 0.23831850228015383
times the goalie change. The secondary adjustment adds 0.30 times
attack and 0.03 times suppression. Confirm the stored player probabilities
against that player's own starting V4 model. The goalie change itself
uses the previous player trial's time-stamped evidence.

Archive immutable input digests, evaluation and issuance times, schedule
snapshot and probabilities under daily/20261214/nhl-starter-close.
On the research host install verify-starters.conf after the opportunity
review drop-in. Recompute all forecasts and check evidence in each
backup manifest. Store the report under research/late-starters.
To retire, stop the new timer and remove the starter verification drop-in.
Leave every receipt intact.
