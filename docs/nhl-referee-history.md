# Can past officials improve estimates of team discipline?

## Plan

Use the [SportsDataverse NHL officials archive](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/nhl_officials)
for **completed games only**. Postgame lists do not establish who was
announced before puck drop. Require the game ID, season and date to match
and two distinct referees with no second assignment that day. Preserve
the ordinary penalty update if no such pair is available. Keep all games.

Repeat the [opportunity forecast](nhl-home-opportunities.md). Fit three
models of officials. Estimate shared total strictness for both sides and
all call types, type-specific strictness shared across teams, and separate
effects by home and away side and type. Add both referee effects in log
intensity when estimating the error used to update each team. Update
officials by 0.005 times the residual per team with 1% decay per game
and 75% carry across summers. Use separate intercept and team updates
as in the original penalty model. No current referee input at prediction
time. Compare future penalty forecast mean squared error with the original
estimates as a mechanism check.

Only change the opportunity correction to the twelve-input forecast.
Compare to the pinned opportunity archive after first reproducing that
archive with officials disabled. Report the original twelve as well.
Select on 2018–21 using accuracy and probability scores. Require gains
in correct count, Brier and log loss on both 2022–24 and the most recent
1,896 games. Use simultaneous weekly intervals across the three changes.
Keep the prospective trial untouched.

## Outcome

Of 14,096 games, 14,082 had a valid crew and 14,081 had both a crew
and penalty counts. The last nine games were absent from the release
and five games had other than two referees. The unchanged calculation
reproduced all archived opportunity probabilities within 1e-10.

| Rule | Screen | Check | Recent | Current | Recent penalty MSE | Recent winner log loss |
|---|---:|---:|---:|---:|---:|---:|
| Original | 2,718 | 2,381 | 1,114 | 367 | 1.83012 | 0.671979 |
| Shared | 2,715 | 2,381 | 1,109 | 365 | 1.82531 | 0.671668 |
| By type | 2,718 | 2,381 | 1,104 | 361 | 1.82531 | 0.671817 |
| By side and type | 2,713 | 2,379 | 1,106 | 363 | 1.82688 | 0.671874 |

The screen chose type-specific adjustment. It tied the original on
the check but worsened log loss and Brier. Recently it forecast
penalties slightly better but missed ten additional winners. The paired
weekly 95% interval for accuracy change across the three comparisons
is −1.00 to −0.05 percentage points. The total penalty models share
the same update in the first two variants so equal MSE is expected.
Keep the existing trial. Reproduce using scripts.nhl_referee_history
and the pinned private officials release under research/officials.
