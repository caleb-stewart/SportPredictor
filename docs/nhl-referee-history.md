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
