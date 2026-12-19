# NHL pregame comparison

## Protocol recorded before testing

Target at least 62% correct on the entire NHL regular-season schedule including overtime and shootouts. Score every game with a verified winner. Retain V4.1 on games with no eligible external observation. Show missing predictions separately and count them as misses for the schedule target. Report log loss and Brier alongside winner accuracy. Do not substitute a filtered group or the best season for the full result.

Compare V4.1 (likelihood) to the NHL partner two-way moneyline after converting each side to implied probability and dividing by the sum. Average US and Canadian probabilities when both qualify. Test fixed 25%, 50%, 75% and 100% market shares. Use the 2024–25 regular season to choose by lowest log loss, then most correct, then least external weight. Include the baseline as a candidate. Evaluate on all of 2025–26 and 2026–27 through December 14, individually and pooled. Report simultaneous paired weekly intervals for changes in winner accuracy. These seasons have been explored before. An archive timestamp is weaker evidence than a recorded pregame observation.

Use only exact game, team, date and start matches with an explicit pregame flag and an update between six hours and ten minutes before scheduled puck drop. Reject duplicates, incomplete markets, post-start and invalid quotes. Accept a two-way total implied probability of 1.00–1.12. For the live comparison also require that both our observation and our prediction are at least ten minutes before game time. Freeze the first paired prediction in the hour before the cutoff using V4.1 if necessary. Treat missing picks as misses in the schedule-wide metric. Keep the website unchanged during validation.

Sources are the [jjerlee NHL archive](https://huggingface.co/datasets/jjerlee/nhl-analytics) and the NHL public partner feeds for the [US](https://api-web.nhle.com/v1/partner-game/US/now) and [Canada](https://api-web.nhle.com/v1/partner-game/CA/now). V4.1 uses expected goals from [MoneyPuck.com](https://moneypuck.com/).
