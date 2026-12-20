# Can earlier models correct enough V4.1 misses?

## Protocol before fitting

Measure where the forecasts disagree across a fixed set of model families. Use one frozen probability per alternative and V4.1 as the reference. Include the V4 blend, goal model, linked schedule, season model, slow Elo support-vector machine with K 10 and 50% carry, linked support-vector machine, slower Elo logistic regression, slow shot credit, regulation winner, shot style, projected goalie, discipline and opponent-adjusted discipline. Use V4.1 where the regulation model was not yet available. Verify every other probability and the outcome, date and year against the pinned reference. The family list draws on previously reported results, so this comparison is exploratory.

Calculate the number of errors that no vote or nonnegative weighted average could change, the remaining disagreements and the share of those disagreements that would need to be decided correctly for 62% across the full schedule. This hindsight bound can diagnose where to seek new information. Never feed it to a model or describe it as achievable accuracy.

Compare the unweighted probability mean and majority vote (tie goes to V4.1, use the mean distance from even odds to express confidence). Also fit three combinations with nonnegative weights summing to one. Use regularized logistic loss on the combined log odds, then fit on disagreements only, then use a smooth approximation to wrong-winner count on disagreements only. For the last fit minimize mean sigmoid loss with a scale of 0.05 log odds. The penalty is 0.005 times the squared distance from equal weights. Fit once per season using previous seasons only with a 500-game minimum and at least 100 prior disagreements. Retain V4.1 if training is insufficient. Quantify each model's changed picks, corrected misses and new errors, plus probability quality.

Keep every game including overtime and shootouts. Select by correct count then log loss in 2018–19 through 2021–22 with no loss of correct picks and both lower log loss and lower Brier than V4.1. Check that choice unchanged in 2022–23 through 2024–25, then 2025–26 and 2026–27 through December 14 separately and together. Use simultaneous weekly intervals. No public rollout on previously inspected games. Inputs include NHL GameCenter, [jjerlee](https://huggingface.co/datasets/jjerlee/nhl-analytics) and [MoneyPuck.com](https://moneypuck.com/data.htm).

## December 20 findings

Among 1,847 recent games, all 14 forecasts agreed on 1,537 winners. Of those calls 895 were correct and 642 were wrong. The remaining 310 disputed games would require 251 correct (81.0%) to reach 1,146 overall. V4.1 got 165 correct on that group. The highest score from the trained combinations was 177. Even a sizeable improvement in choosing between these predictions leaves substantial work for new inputs.

| Model | Screen / 4,533 | Check / 3,936 | Recent / 1,847 | Recent log loss |
|---|---:|---:|---:|---:|
| V4.1 | 2,726 | 2,396 | 1,060 | 0.673907 |
| Average | 2,728 | 2,397 | 1,065 | 0.673669 |
| Vote | 2,734 | 2,400 | 1,066 | 0.673655 |
| All-game logistic | 2,733 | 2,399 | 1,072 | 0.673654 |
| Disagreement logistic | 2,731 | 2,406 | 1,072 | 0.673802 |
| Smooth winner error | 2,741 | 2,388 | 1,072 | 0.673832 |

The initial selection, smooth winner error, lost eight in the next three seasons. Both logistic combinations improved winner counts and probability scores in all three periods. Each corrected 29 misses and introduced 17 errors recently. The simultaneous weekly 95% interval for the gain was −0.32 to +1.62 percentage points. The reference remains in use. Run python -m scripts.nhl_disagreement with the private V4 root and an unused destination. The metrics file includes hashes, annual weights, diagnostics and uncertainty.
