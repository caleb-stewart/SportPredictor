# NHL pregame comparison

## Protocol recorded before testing

Target at least 62% correct on the entire NHL regular-season schedule including overtime and shootouts. Score every game with a verified winner. Retain V4.1 on games with no eligible external observation. Show missing predictions separately and count them as misses for the schedule target. Report log loss and Brier alongside winner accuracy. Do not substitute a filtered group or the best season for the full result.

Compare V4.1 (likelihood) to the NHL partner two-way moneyline after converting each side to implied probability and dividing by the sum. Average US and Canadian probabilities when both qualify. Test fixed 25%, 50%, 75% and 100% market shares. Use the 2024–25 regular season to choose by lowest log loss, then most correct, then least external weight. Include the baseline as a candidate. Evaluate on all of 2025–26 and 2026–27 through December 14, individually and pooled. Report simultaneous paired weekly intervals for changes in winner accuracy. These seasons have been explored before. An archive timestamp is weaker evidence than a recorded pregame observation.

Use only exact game, team, date and start matches with an explicit pregame flag and an update between six hours and ten minutes before scheduled puck drop. Reject duplicates, incomplete markets, post-start and invalid quotes. Accept a two-way total implied probability of 1.00–1.12. For the live comparison also require that both our observation and our prediction are at least ten minutes before game time. Freeze the first paired prediction in the hour before the cutoff using V4.1 if necessary. Treat missing picks as misses in the schedule-wide metric. Keep the website unchanged during validation.

Sources are the [jjerlee NHL archive](https://huggingface.co/datasets/jjerlee/nhl-analytics) and the NHL public partner feeds for the [US](https://api-web.nhle.com/v1/partner-game/US/now) and [Canada](https://api-web.nhle.com/v1/partner-game/CA/now). V4.1 uses expected goals from [MoneyPuck.com](https://moneypuck.com/).

## Results and operation

The 2024–25 screen selected unchanged V4.1. The recent 1,847 games contained 916 with both qualifying observations, 324 with one and 607 without. V4.1 called 1,060 correctly. The four weights in ascending order got 1,058, 1,045, 1,055 and 1,053 correct. Half weight reduced log loss from 0.67391 to 0.67315 but lost 15 winners. No promotion. Archived timestamps lack a verified local observation time.

For reproduction, use the two Parquet files named in scripts/nhl_consensus_replay.py from the pinned dataset revision under research/pregame-prices. Install PyArrow in the research environment. Run python -m scripts.nhl_consensus_replay with the private V4 root and a new output directory. Never add the downloaded files to Git.

The separate sportpredictor-nhl-consensus.timer checks every ten minutes. Only when an unmatched game is 10–70 minutes away can the worker read one US and one Canadian feed. Provider failures stop the batch and set a cooldown, respecting Retry-After. It uses the first valid V4.1 receipt and saves immutable pick files under daily/20261214/nhl-consensus. A missing market leaves all variants at V4.1. The cohort begins December 19 at 20:30 UTC. Only verified finals are scored. The latest.json summary counts missed forecasts against the full-schedule target. The audit ends at the season boundary. The release and app are independent of the experiment.
