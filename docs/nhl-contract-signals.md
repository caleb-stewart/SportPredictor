# Can a new estimate of player value correct consensus mistakes?

The 14-model comparison left 642 recent errors unchanged under every nonnegative blend. Use a different information source, the [open NHL contracts archive](https://github.com/ehlersio/nhl-contracts), and forecast which players will receive ice time from the [earlier-game deployment study](nhl-ice-time.md). Player boxes and reference forecasts include [jjerlee](https://huggingface.co/datasets/jjerlee/nhl-analytics) and [MoneyPuck.com](https://moneypuck.com/data.htm) inputs.

## Plan before fitting

Use only raw dated source claims with both a signing date and a publication time, conservatively delayed until at least the second calendar day after both. Do not use merged contract statuses, future buyouts, injury end dates, cumulative season statistics or actual game lineups. Estimate perceived value from the most recently signed deal with reported yearly value, cap hit or annualized total in the last eight years. An announced extension can convey information before taking effect. This is a value signal, not the cap actually charged. Ignore missing IDs and implausible values. Resolve multiple reports for a signing by source tier and publication date. Use three million dollars as the neutral estimate for missing information. Record projected ice-time coverage, not just the number of claims available.

The main archive publication is in summer 2024. Start assessment with 2024–25 and use it for the preliminary check. Require three valid games this season for each team. Use the previous 4 and 12 available games to project usage. Keep V4.1 when history is insufficient. Test fixed log-odds adjustments of 0.08 per million difference in projected skater mean annual value over four games, the same over twelve, half the four-game adjustment, and an additional 0.03 per million for the goalie on the four-game adjustment. For a separate exploratory regression, fit a regularized offset to earlier seasons starting 2024–25 using those two windows, differences in coverage and changes in projected value. For the 2024–25 screen consider only fixed variants, requiring at least V4.1 accuracy and improved log loss and Brier. Pick the highest correct count then lowest log loss. Evaluate all 1,847 recent regular-season winners through December 14, with simultaneous paired weekly intervals across all five. No market quotes or salaries collected after puck drop may affect a prediction. Previously reviewed games cannot establish future reliability.

## December 20 results

For eligible games the four-game projection matched historical contract reports to 97.74% of skater ice time in 2024–25, 96.59% in 2025–26 and 96.49% in the partial current season. These rates describe known values from the last eight years. They do not establish current payroll. The first 108 recent games without adequate season history retained V4.1.

| Model | Screen / 1,312 | Recent / 1,847 | Recent log loss |
|---|---:|---:|---:|
| V4.1 | 790 | 1,060 | 0.673907 |
| Four games | 792 | 1,056 | 0.674650 |
| Twelve games | 792 | 1,058 | 0.674264 |
| Half weight | 793 | 1,059 | 0.674134 |
| Including goalie | 788 | 1,059 | 0.674732 |
| Learned | V4.1 fallback | 1,044 | 0.678333 |

The initial selection was half weight. The recent simultaneous weekly interval for its change was −1.27 to +1.16 percentage points. Do not promote. Reproduce with python -m scripts.nhl_contract_signals using the private V4 root, original ice time inputs and a fresh output directory. Retain claims.parquet under research/nhl-contracts from the rolling release dated December 20 at 01:09 UTC. The code pins its digest. The source documents and IDs were assembled retrospectively.
