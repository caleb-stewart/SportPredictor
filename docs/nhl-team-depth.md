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

## Outcome

Dates and team identities matched across all 14,096 games. Omit 48
team boxes from updates. Eight had fewer skater goals than the official
total after removing the shootout credit. Forty had a skater credited
with more goals than shots. In the 1,896 recent games, 1,560 had ten
usable games on both sides and 1,071 had 25.

| Starting forecast and selection | Screen / 4,533 | Check / 3,936 | Recent / 1,896 | Current / 584 |
|---|---:|---:|---:|---:|
| V4.1 | 2,726 | 2,396 | 1,089 | 355 |
| With lower nine shares | 2,744 | 2,386 | 1,080 | 354 |
| Twelve | 2,744 | 2,393 | 1,107 | 360 |
| With lower nine shares | 2,745 | 2,391 | 1,095 | 359 |
| Twelve with opportunities | 2,718 | 2,381 | 1,114 | 367 |
| With all ten-game depth inputs | 2,731 | 2,392 | 1,092 | 360 |
| Half-adjusted fourteen | 2,722 | 2,388 | 1,111 | 360 |
| With lower nine shares | 2,741 | 2,387 | 1,103 | 361 |

The selected correction to the opportunity forecast gained 13 then
11 winners in the earlier periods. It lost 15 in 2025–26 and seven in
the partial season. The recent simultaneous 95% interval was −2.57 to
+0.25 percentage points. The shot and assist breadth adjustment alone
lost 15 recent winners against the same forecast. None of the 32
alternatives improved upon 1,114. Keep the live trials unchanged.

Reproduce using python -m scripts.nhl_team_depth with the private V4 root
and a new destination. Keep release.json and the twelve player_box
parquet files in research/depth-input.
