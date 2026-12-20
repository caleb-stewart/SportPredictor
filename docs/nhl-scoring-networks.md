# NHL scoring partnerships

## Plan before testing

Can knowing which scorers and assist partners are likely to dress reveal
information beyond team and goalie ratings? [Prior pair valuation work](https://www.ida.liu.se/~patla00/publications/mlsa2018-hockey.pdf)
motivates looking at pairs. We observe goal credits, without measuring
the actual time each pair plays together. Use the [jjerlee archive](https://huggingface.co/datasets/jjerlee/nhl-analytics)
and [MoneyPuck.com](https://moneypuck.com/data.htm) 2023–24 roster boxes.
Use the same game checks, including matching final goals, calendar dates,
team identities and total ice times as in the previous studies.

Use regulation scoring records with player IDs and earlier rosters.
Project participation by frequency in the last three and twelve available
games of this season. Use a 180-day half-life for individual goal and
assist rates, adding 30 games at typical skater rates for shrinkage.
Retain individual histories across trades. For the last 36 available
team games measure how much scoring, how many assist pairs and how
many repeated partnerships the projected lineup retains. Measure the
change from the 12-game to three-game projection separately. Record
concentration of goals and partnerships as a control.

Use V4.1 for teams short of three current-season games or twelve total
games of history. Fit previous-season offsets for individual production,
retention, changes, concentration and their combination. Select by the
same 2018–21 rule as the home power-play study. Check 2022–24 and
report 2025 and 2026 through December 18 and pooled on every game.
Measure incremental effects of the selected correction on the frozen
14-input combination. Report corrected and lost calls on unanimous
games and uncertainty using calendar weeks. Never use a target lineup,
current-day goal record or final season player total in the forecast.
