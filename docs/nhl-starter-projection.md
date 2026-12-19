# Project the starting goalie before using goalie strength

## Follow-up plan

The [rotation test](nhl-shot-talent.md) improved winner counts in each block, although the changes were small. Try learning how teams rotate their goalies separately from who wins the game. The target is the first goalie facing a usable shot, a proxy for the starting goalie. Compare a simple frequency rule to a model learned from previous seasons. Include an unknown choice for a goalie absent from the last 20 valid games. Count an unanticipated player as a miss on goalie identity. Keep player identifiers out of the regression. Evaluate goalie identity over all verifiable team starts with at least five prior games, including traded players and first starts.

Use earlier starts in windows of 3, 10 and 20 team games, time since last appearance, consecutive starts, consecutive dates, home ice, and earlier shot-based goalie effects. Fit a conditional choice model among past goalies and an unknown option. Use the probability-weighted goalie effect for both teams. Compare corrections for this projection alone, a top choice only, and a rotation estimate fitted jointly with the [regulation rating features](nhl-regulation.md). Include a joint regulation model with the earlier fixed rotation rule as a control. Score every game. Keep the prior windows, winner selection rule, fallbacks and paired intervals from the [shot context study](nhl-shot-context.md). The previously reviewed data can suggest hypotheses, with verification reserved for future pregame observations.

Raw archive credit goes to [MoneyPuck.com](https://moneypuck.com/data.htm) and [jjerlee](https://huggingface.co/datasets/jjerlee/nhl-analytics).

## Replay on December 19, 2026

The learned projection improved first-goalie identity in each of ten seasons. In the two recent seasons it identified 2,464/3,671 (67.12%) compared with 2,223/3,671 (60.56%) for frequency with a rest adjustment. Of these, 87 team starts were by someone absent from the team's last 20 usable starts. No credit was awarded for an unidentified goalie. Only the goalie proxy comparison needs a known starter record. All winner scores below include every game.

| Pregame method | Screen / 4,533 | Check / 3,936 | Recent / 1,847 | Recent log loss |
|---|---:|---:|---:|---:|
| V4.1 | 2,726 | 2,396 | 1,060 | 0.673907 |
| Probability-weighted goalie | 2,734 | 2,396 | 1,065 | 0.674333 |
| Most likely goalie | 2,735 | 2,395 | 1,060 | 0.674174 |
| Regulation plus learned rotation | 2,702 | 2,393 | 1,064 | 0.674452 |
| Regulation plus fixed rotation | 2,701 | 2,385 | 1,058 | 0.674391 |

The initial selection was the most likely goalie. It tied the reference on recent winners, changing 44 picks with 22 corrections. The weighted approach corrected 18 misses and introduced 13, a gain of 0.27 percentage points with a simultaneous weekly 95% interval of −0.60 to +1.14. That model picked 736/1,312 and 329/535 correctly. Probability quality deteriorated in the pooled recent period. Keep V4.1 in production.

Run python -m scripts.nhl_starter_projection with the same private V4 root as the shot context study and a fresh output directory. The metrics file reports all game scores, skipped box IDs and season-level goalie counts. The private Home Lab copy under research/shot-context-20261219 preserves the original ZIPs and frozen baseline with checksums.

## Cross-check against the NHL starter archive

The first goalie facing a valid MoneyPuck.com shot agreed with all 3,598 recent starts with both a shot label and a unique official NHL starter. The proxy disagreed four times in the screen and once in the check. Of 3,694 possible recent team starts, 3,616 had official labels. Leave the other 78 unverified. This limitation affects the goalie identity check only.

| Correct official starter, common predictions | Screen / 9,030 | Check / 7,771 | Recent / 3,611 |
|---|---:|---:|---:|
| V4 rotation | 5,755 | 4,950 | 2,270 |
| Earlier goalie ranker | 5,837 | 5,029 | 2,350 |
| Shot-based conditional choice | 5,979 | 5,232 | 2,424 |

On the recent matched starts the new model got 67.13% right, compared with 65.08% for the earlier ranker and 62.86% for the V4 rotation. Counting missing predictions as misses over all 3,616 official starts gives 2,424, 2,353 and 2,273 correct respectively. This measures only starter identity. It does not establish better game predictions. Run python -m scripts.nhl_starter_audit with the private V4 root and a fresh result directory. It checks both the official input bundle and the original goalie-calibrated replay digest.
