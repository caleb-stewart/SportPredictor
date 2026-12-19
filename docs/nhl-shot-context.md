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

## Results on December 19, 2026

Of 1,202,108 shot records linked to the 14,047 scheduled games, 1,139,876 passed the game, period, skater and empty-net checks. The audit withheld 149 game updates including one missing box. Even a rejected box retains its original place in the schedule. The initial season fits only the shot model. All recent games were evaluated, including five that fell back to V4.1 because of insufficient history.

| Predictor | Screen / 4,533 | Check / 3,936 | Recent / 1,847 | Recent log loss |
|---|---:|---:|---:|---:|
| V4.1 | 2,726 | 2,396 | 1,060 | 0.673907 |
| Close | 2,722 | 2,394 | 1,052 | 0.673318 |
| Score state | 2,707 | 2,391 | 1,057 | 0.674744 |
| Finishing | 2,717 | 2,379 | 1,039 | 0.675296 |
| Style matchups | 2,728 | 2,386 | 1,057 | 0.672956 |
| Combined | 2,708 | 2,380 | 1,037 | 0.675403 |

The screen chose style matchups. The ten-winner drop on the next three seasons and three-winner drop on the recent games fail to support a switch. The simultaneous weekly 95% interval for the recent accuracy change was −1.94 to +1.61 percentage points. No promotion.

To reproduce with PyArrow, put the twelve annual ZIPs under research/nhl-shots in the private V4 root. The 2026 file updates in place on the public site. Preserve the original file and never replace it with a newer version. The module verifies all digests. Supply the game and probability archives used for the regulation study. Run python -m scripts.nhl_shot_context with the root and a new result directory. The audit in metrics.json includes all skipped game IDs. Keep the raw records and outputs out of Git.
