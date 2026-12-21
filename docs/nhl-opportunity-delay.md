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

## Results

The zero-delay build reproduced all twelve components and both final
probabilities within 1e-10. Correct counts for V4.1 and the unmodified
twelve were 355 and 360. V4.1 had log loss 0.657291 and Brier 0.232652.

| Additional delay | Correct / 584 | Pick changes vs zero | Fixed / lost vs V4.1 | Log loss | Brier |
|---|---:|---:|---:|---:|---:|
| None | 367 | 0 | 21 / 9 | 0.654426 | 0.231336 |
| One day | 368 | 1 | 21 / 8 | 0.654324 | 0.231290 |
| Two days | 366 | 3 | 19 / 8 | 0.654321 | 0.231294 |

Without artificial delays the change against V4.1 was zero in September,
−3 in October, +11 in November and +4 in December. The simultaneous
weekly 95% interval for that change was +0.15 to +3.96 percentage points
across this six-way delay test. It does not account for selecting this
method from many previous experiments. Removing November leaves a net
gain of one winner in 375 games. Preserve the original rule and use the
freshest available inputs for an independent private test.

Reproduce using scripts.nhl_opportunity_delay with the private V4 root
and a fresh directory.
