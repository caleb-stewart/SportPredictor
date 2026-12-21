# Are opponent-specific surprises persistent?

[Hamilton, Kalenkova and Roughan (2025)](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0338261)
show how Elo ratings can depend on the choice of opponents when
head-to-head preferences are intransitive. Test whether earlier NHL
games contain useful matchup information beyond an overall strength
rating. The prior [rating lab](rating-lab.md) studied simple head-to-head
forecast errors. Here separate the part explained by either team's
performance across the whole opponent network.

## Plan

Use four signed surprises against V4.1, from the earlier
[change point study](nhl-change-points.md). These are the winner,
capped margin, all-situations expected goal difference and five-on-five
expected goal difference. For each channel maintain weighted sums and
appearance counts for each pair of clubs. Discount by calendar time
with a 180-day half-life. Before each game date estimate one rating
per team minimizing the weighted squared residuals for all earlier
games with a ridge penalty of ten. For any pair remove the predicted
difference in ratings from the pair sum, then shrink the remaining
average towards zero with three prior meetings.

Compare five feature sets. Use network rating differences alone,
matchup residuals alone, common-opponent differences (matching the
smaller recency weight against each shared opponent), length-three
paths of the residual matrix, and a joint correction. For paths
exclude all terms revisiting an endpoint so they never use the direct
edge. Learn signed effects through regularized log-odds offsets on
previous seasons. Retain the original forecast until both clubs have
five previous games. Update only after all games on the date have been
predicted. Preserve every outcome.

Test V4.1, twelve, opportunity and half independently. Select by the
existing 2018–21 accuracy and probability screen. Require an improvement
in correct winners, log loss and Brier against the starting method in
both 2022–24 and 2025 onwards. Include simultaneous paired weekly
intervals for the 20 comparisons and the current-season counts. Use
the same archived sources through December 20. Leave the independent
pregame trial unchanged.
