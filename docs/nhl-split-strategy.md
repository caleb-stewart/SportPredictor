# Separate decisions on disputed and unanimous games

The [start-time analysis](nhl-puck-drop.md) suggested using the joint timing correction only where 14 earlier predictions agreed. This was motivated by the recent results. Reusing these games may exaggerate its performance. Only a new pregame comparison can resolve this concern.

For split decisions compare three frozen combinations from the [disagreement study](nhl-disagreement.md), namely the all-game logistic combination, the split-only logistic combination and the majority vote. For unanimous decisions keep V4.1, apply the joint correction in full, or apply half its log-odds change. Include one adaptive strategy that chooses between these nine combinations separately at the start of each season by most correct then lowest log loss in previous seasons. Require at least 500 previous games. Retain V4.1 when history is insufficient. Do not feed current-season results into any selection. Count correct predictions over every scheduled game.

Select a reference challenger by 2018–19 to 2021–22 results, requiring accuracy at least V4.1 and better log loss and Brier. Rank by winner count then log loss. Check without changing selection on 2022–23 to 2024–25 and recent 2025–26 plus 2026–27 through December 14. Measure simultaneous weekly intervals and split performance. Report the schedule adjustment's incremental contribution separately. Inputs include NHL game records, [jjerlee](https://huggingface.co/datasets/jjerlee/nhl-analytics) and [MoneyPuck.com](https://moneypuck.com/data.htm).

## December 20 findings

| Disputed / unanimous | Screen / 4,533 | Check / 3,936 | Recent / 1,847 | Partial 2026–27 / 535 |
|---|---:|---:|---:|---:|
| V4.1 | 2,726 | 2,396 | 1,060 | 326 |
| Vote / unchanged | 2,734 | 2,400 | 1,066 | 331 |
| Vote / full | 2,730 | 2,394 | 1,071 | 332 |
| Vote / half | 2,733 | 2,401 | 1,066 | 332 |
| Pooled / unchanged | 2,733 | 2,399 | 1,072 | 331 |
| Pooled / full | 2,729 | 2,393 | 1,077 | 332 |
| Pooled / half | 2,732 | 2,400 | 1,072 | 332 |
| Conditional / unchanged | 2,731 | 2,406 | 1,072 | 330 |
| Conditional / full | 2,727 | 2,400 | 1,077 | 331 |
| Conditional / half | 2,730 | 2,407 | 1,072 | 331 |
| Annual choice | 2,732 | 2,397 | 1,071 | 330 |

The initial selection was vote with unchanged unanimous calls. It gained six recently, with a simultaneous 95% weekly interval of −0.76 to +1.41 percentage points. The full schedule adjustment on unanimous calls lost four in the screen, lost six in the check and gained five recently.

The pooled combination and full correction picked 332 of 535 (62.06%) this season and 745 of 1,312 (56.78%) last season. The pooled result of 1,077/1,847 (58.31%) is 69 short of the full recent target. Its recent advantage was 0.92 percentage points with a simultaneous interval of −0.16 to +2.00. The partial-season figure comes from a repeatedly analyzed period and a method chosen after seeing recent results. It does not demonstrate a reliable 62%. Do not promote.

Use python -m scripts.nhl_split_strategy with the private V4 root and a new destination. It verifies the two input digests and checks the shared winners and baseline probabilities before applying any rule.
