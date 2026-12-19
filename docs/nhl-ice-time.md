# Player ice time and team strength

## Forecast design

The question is whether changing personnel can tell us more than V4.1 already learns from team results. Following [Macdonald's ridge regression research](https://www.degruyterbrill.com/document/doi/10.1515/1559-0410.1447/html), estimate player contributions with shrinkage. Here the observations are whole games. Team-level outcomes cannot separate line mates who play similar minutes. This estimates associations, without interpreting the player effects as causal.

Train a ridge regression each month on up to three earlier years of regular-season games with 365-day half-life. Estimate goal margin, expected goal margin and winner effects jointly from home minus away skater and goalie ice time shares. Include a separate team effect to absorb team context. Project each side from its own last four and last 12 validated boxes. Compare each to its last 36 for lineup changes. Do not use the target game's actual roster or ice time. A team needs three earlier games this season. Leave V4.1 unchanged on missing rows. Test player strength, goalie effects, lineup change, team-and-player strength and a combined model as regularized corrections to V4.1 using earlier seasons only.

Use 2013–14 and 2014–15 to initialize player estimates. Fit corrections from 2015–16 forward. Rank by correct picks then log loss on 2018–19 through 2021–22, requiring both log loss and Brier to improve on V4.1. Compare the selected rule on 2022–23 through 2024–25 and on the 1,847 recent evaluation games without reselecting. Include every alternative for transparency. Resample calendar weeks and use a simultaneous 95% interval across changes. Treat these previously explored seasons as retrospective evidence only.

Data come from the [jjerlee NHL archive](https://huggingface.co/datasets/jjerlee/nhl-analytics), the frozen NHL game records, and [MoneyPuck.com](https://moneypuck.com/data.htm) for the missing 2023–24 player games and expected goals. Only game-level observations are inputs. Ignore all cumulative and end-of-season fields.

## December 19 results

The player archive lacked 2023–24. The separate skater and goalie files from MoneyPuck.com supplied all 1,312 games. Normalize eight midnight date strings and omit the training update for game 2020020634, where the home goalie records total just 40 minutes. That leaves 16,506 valid pregame history updates in 16,507 games including the two warmup seasons. No games were removed from the prediction comparison.

The screen retained V4.1. The five modifications lost between four and ten winners on the screen. Lineup change alone lost eight more on the intermediate seasons, then gained three recently (1,063 vs 1,060 of 1,847). The simultaneous 95% interval for the recent gain was −0.94 to +1.26 percentage points. Of these games, 108 used the original forecasts without a correction. Do not promote.

To reproduce in a research environment with PyArrow, run python -m scripts.nhl_ice_time with the V4 data root and a new output directory. Put player_box.parquet and games.parquet from the revision in scripts/nhl_consensus_replay.py and the 2023 regular season game-level skater and goalie ZIPs from MoneyPuck.com under research/pregame-prices. The script checks the exact file digests before use.
