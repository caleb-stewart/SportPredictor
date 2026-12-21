# Expected penalties with delayed feeds

Test the [twelve-input combined forecast](nhl-home-opportunities.md)
selected after inspecting this season. Freeze its weights and regression
using only training seasons through 2025–26. Before grading, require the
zero-delay rebuild to match both the twelve-input probabilities and the
corrected forecast for all 584 regular season games through December 20.

Keep the original nine-member predictions including the NHL penalty
rating, verified scores and scheduled dates. Withhold one and two extra
calendar days of the two supplementary team ratings, discipline events,
and the opportunity correction's penalty and five-on-four information.
Use the archived sources as they were in the replay, including existing
gaps on December 19–20. Count all games. Measure changes in picks,
accuracy, Brier and log loss. Report paired comparisons against V4.1,
monthly contributions and uncertainty. This tests sensitivity to data
delivery. No new outcomes or independent confirmation are implied.
