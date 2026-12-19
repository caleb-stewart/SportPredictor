# Can possession after faceoffs and turnovers predict NHL wins?

## Design before testing

[Research on events after faceoffs](https://arxiv.org/abs/1902.02397) motivates measuring what teams do next. Use regular-season events from the [jjerlee archive](https://huggingface.co/datasets/jjerlee/nhl-analytics) and the V4.1 forecast archive, which includes [MoneyPuck.com](https://moneypuck.com/data.htm) expected goals. The downloaded shift data only cover 2026–27. Exclude shifts from the historical comparison.

Check game dates, teams, event IDs, elapsed times and goal totals excluding shootout points. Interpret the clock as minutes and seconds followed by a zero field. The archive stores events by ID, so sort by clock within period. For each faceoff, turnover or hit, find the next unblocked attempt (including goals) at a strictly later clock time within ten seconds in the same regulation period. Stop at the next faceoff. Ignore attempts with conflicting team identities at one time. Use regulation counts and measure both events created and allowed.

Compare five separate team histories and their combination as corrections to V4.1.

* Faceoff wins by zone, offensive zone starts, immediate attempts after wins and losses.
* Takeaways, defensive giveaways and immediate shooting opportunities after turnovers.
* Hits by zone, blocks and quick attacks after contact.
* Noncoincident minor penalties, penalties taken in the offensive zone, obstruction and drawn minors.
* Sustained pressure including rapid follow-up shots, shots off opponent attempts and offensive starts.

Use the [shot context](nhl-shot-context.md) team history rules with 10 and 40 game half-lives, discount prior season weight by half and require five usable earlier games per side. Predict each date before updating any team. Fit regularized logistic offsets on previous seasons only. Keep V4.1 on insufficient history. Compare all regular season winners, including overtime and shootouts. Select by correct count then log loss among options with at least baseline accuracy and better log loss and Brier on 2018–19 to 2021–22. Check without reselection on 2022–23 through 2024–25 then 2025–26 and 2026–27 through December 14. Report simultaneous weekly intervals. Results from these repeatedly explored seasons are retrospective.

## December 19 results

Verified 4,335,988 regulation events through December 14. Game 2017020879 lacks a play log. Skip its history update only. The input archive is playbyplay.parquet from revision 857539bfbc35d8c715f20e24faf079d11d292e54 under research/pregame-prices. Run python -m scripts.nhl_possession with the private V4 root and a new directory.

| Predictor | Screen / 4,533 | Check / 3,936 | Recent / 1,847 | Recent log loss |
|---|---:|---:|---:|---:|
| V4.1 | 2,726 | 2,396 | 1,060 | 0.673907 |
| Faceoffs | 2,708 | 2,381 | 1,051 | 0.674130 |
| Turnovers | 2,740 | 2,375 | 1,049 | 0.672773 |
| Contact | 2,742 | 2,395 | 1,057 | 0.673046 |
| Discipline | 2,750 | 2,388 | 1,075 | 0.674832 |
| Pressure | 2,730 | 2,391 | 1,042 | 0.674433 |
| Combined | 2,725 | 2,385 | 1,067 | 0.673863 |

The screen chose discipline. Among 143 recent pick changes, 79 corrected a miss and 64 introduced one. The 95% weekly simultaneous interval for the accuracy change was −0.89 to +2.52 percentage points. It gained ten winners in 2025–26 and five in the partial season, but lost eight on the intermediate check. Its recent log loss worsened. The website remains on V4.1.
