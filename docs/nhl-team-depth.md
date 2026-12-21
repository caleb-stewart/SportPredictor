# Does distributed production predict NHL winners?

## Plan before testing

[Wiwad's 2026 Total Depth Index study](https://www.hockeydecoded.com/static/papers/Wiwad_TDI_20260111.pdf)
suggests measuring how evenly players contribute in earlier games.
Adapt the idea to the [SportsDataverse player box scores](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/nhl_player_boxscores)
for 2015–16 through December 20, 2026. Check archive hashes, regular
season IDs, dates, teams, roster sizes, minutes and goal totals. Keep
every prediction in the evaluation even if a prior box is unavailable.
Use the [existing forecasts](nhl-home-opportunities.md) including inputs
from [MoneyPuck.com](https://moneypuck.com/data.htm).

Use one minus Gini for shots on goal, assists and ice time among dressed
skaters. Set assist breadth to zero with no assists. This simplified
measure omits expected goals and blocked attempts. Compare against raw
shot and assist volume. More shots give more skaters a chance to appear
in the totals. As a separate check estimate the probability two distinct
shots came from different skaters minus the probability expected from
their ice time shares. Repeat for assists using zero for fewer than two
assists. Finally test the share of minutes, shots and points contributed
by the nine least-used skaters. Break minute ties by player ID.

Use home minus away averages of the previous ten valid games this season,
requiring ten for each team. Test breadth, volume, both, adjusted breadth,
lower nine shares and all together. Test all except volume interacted
with playing on consecutive days and test all features over 25 games.
Use previous seasons for the regularized probability correction on each
of V4.1, twelve, twelve with opportunities and half-adjusted fourteen.
Forecast before using a game's player records. Keep starting probabilities
for insufficient history.

Select on season starts 2018–21 by correct winners then log loss with
no loss in correct winners and improved log loss and Brier. Report the
2022–24 check, recent 2025–26 season starts and each of those individual
seasons. Compare simultaneous 95% weekly intervals across all 32 tests.
These repeated replays are for development. No change to live picks.
