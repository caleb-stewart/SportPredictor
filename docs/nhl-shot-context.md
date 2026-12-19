# Can earlier shot patterns help identify the winner?

V4.1 missed 787 of 1,847 recent NHL winners through December 14. Of those misses, 562 came on games with a favorite below 60%. This diagnostic motivates a test of extra team information. Score the entire schedule, including overtime and shootouts, for every comparison. Never select rows by the actual game state or by confidence.

## Plan before fitting

Use the [MoneyPuck.com season shot files](https://moneypuck.com/data.htm) from 2015–16 through December 14, 2026 and the same [game archive](https://huggingface.co/datasets/jjerlee/nhl-analytics) and frozen predictions as the [regulation study](nhl-regulation.md). Audit team codes, running score, shot identifiers and final goals with the shootout point removed. Skip a suspect game's history update while retaining its pregame prediction.

Estimate shot value with logistic regression on earlier seasons only, excluding extra time and empty nets. Use shot distance, angle, rebounds and skater advantage. Reserve 2015–16 to initialize. Compare five corrections to V4.1.

* Even strength when tied or within one in the first two periods.
* Chances by score state, including late close games.
* Finishing and prevention relative to predicted shot value by strength.
* Matchups between one team's attacking style and its opponent's chances allowed, by location, rebound and skater advantage.
* All four groups together.

Track short and longer team histories with 10 and 40 game half-lives and half carryover each offseason. Use only earlier dates with at least five usable games per team. Fit the same prior-season regularized logistic correction as the ice time study. Default to V4.1 whenever history or training is insufficient.

Select by highest correct count then lowest log loss in 2018–19 through 2021–22. Require both lower log loss and Brier and at least as many correct as V4.1. Check on 2022–23 through 2024–25, then 2025–26 and partial 2026–27 separately and pooled. Show simultaneous weekly intervals for the family. Prior exploration of these seasons makes this a retrospective test. A reliable 62% requires independent evidence from forecasts saved before the games.
