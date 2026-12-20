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

## Results on December 20

The data passed roster and goal checks on 14,068 of 14,078 games.
Histories were sufficient on 1,760 of the 1,878 recent games. The
selection retained V4.1. No alternative matched its screen winner count.

| Adjustment | Screen / 4,533 | Check / 3,936 | Recent / 1,878 | Shared misses fixed / correct lost | Added to 14 forecasts, recent |
|---|---:|---:|---:|---:|---:|
| None | 2,726 | 2,396 | 1,077 | 0 / 0 | 1,093 |
| Production | 2,723 | 2,391 | 1,080 | 8 / 12 | 1,092 |
| Retention | 2,710 | 2,384 | 1,066 | 8 / 15 | 1,090 |
| Change | 2,713 | 2,382 | 1,070 | 4 / 8 | 1,089 |
| Concentration | 2,708 | 2,408 | 1,060 | 3 / 3 | 1,089 |
| Combined | 2,715 | 2,390 | 1,074 | 10 / 12 | 1,097 |

The three extra recent correct picks for production came with a
simultaneous weekly interval of −1.13 to +1.45 percentage points and
higher log loss. The four additional correct decisions in the last
column were seen after comparing all methods and are exploratory.
Do not promote. Run python -m scripts.nhl_scoring_networks with the
private root and an unused destination after the December extension.
