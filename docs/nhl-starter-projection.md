# Project the starting goalie before using goalie strength

## Follow-up plan

The [rotation test](nhl-shot-talent.md) improved winner counts in each block, although the changes were small. Try learning how teams rotate their goalies separately from who wins the game. The target is the first goalie facing a usable shot, a proxy for the starting goalie. Compare a simple frequency rule to a model learned from previous seasons. Include an unknown choice for a goalie absent from the last 20 valid games. Count an unanticipated player as a miss on goalie identity. Keep player identifiers out of the regression. Evaluate goalie identity over all verifiable team starts with at least five prior games, including traded players and first starts.

Use earlier starts in windows of 3, 10 and 20 team games, time since last appearance, consecutive starts, consecutive dates, home ice, and earlier shot-based goalie effects. Fit a conditional choice model among past goalies and an unknown option. Use the probability-weighted goalie effect for both teams. Compare corrections for this projection alone, a top choice only, and a rotation estimate fitted jointly with the [regulation rating features](nhl-regulation.md). Include a joint regulation model with the earlier fixed rotation rule as a control. Score every game. Keep the prior windows, winner selection rule, fallbacks and paired intervals from the [shot context study](nhl-shot-context.md). The previously reviewed data can suggest hypotheses, with verification reserved for future pregame observations.

Raw archive credit goes to [MoneyPuck.com](https://moneypuck.com/data.htm) and [jjerlee](https://huggingface.co/datasets/jjerlee/nhl-analytics).
