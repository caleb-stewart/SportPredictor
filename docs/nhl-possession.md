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
