# NHL forecasts during a detailed shot-feed outage

## Plan

The expanded trial keeps its original fallback. Compare two independent
alternatives for times when detailed shots are unavailable but verified
team data and possession events still arrive. Keep every other input
including player projections already present in the base forecast.
Remove shot style, the new goalie rotation model and the separate
opponent-adjusted quality correction. Train the remaining 12 weights on
previous seasons with the original constrained logistic pooling rule.
When all twelve agree use the nine-member timing adjustment since those
nine necessarily agree too. Test this directly and with half the
special-teams correction in log odds. No new data is required at game
time beyond the team and event records.

Use the existing nine-member fallback as the primary reference. Select
on 2018–21 requiring at least as many winners and improved Brier and log
loss, then rank by winners and log loss. Compare to 2022–24 and the
1,896 games starting in 2025 through December 20. Require improved
accuracy and probability scores over the fallback in both later periods
to justify a new private test. Report paired weekly intervals and full
14-member performance. This measures a simulated outage across all
games. It is not prospective evidence.
