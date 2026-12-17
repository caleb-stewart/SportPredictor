# Hockey confidence audit

On December 17, 2026 we checked the private V4 replay through December 14. The inputs were the frozen NHL blend (including MoneyPuck.com expected goals) and WHL combined model (HockeyTech). These are retrospective results. The production WHL model and prospective trials are separate.

In the 2026–27 WHL sample, the 51 favorites with at least 70% predicted probability averaged 75.3% and won 30 games (58.8%). Of those, 46 were home teams. Compare the same July 1 through December 14 window within each season, filtering for a predicted home win probability of at least 0.70.

| WHL season starts | Home wins | Predicted home win rate | Actual home win rate |
| --- | ---: | ---: | ---: |
| 2015 to 2024 pooled | 381 / 493 | 76.6% | 77.3% |
| 2025 | 46 / 60 | 76.6% | 76.7% |
| 2026 | 27 / 46 | 75.5% | 58.7% |

The latest group is small, includes repeated teams and was identified after seeing outcomes. The comparison motivates testing season carryover and home advantage separately. It does not establish a persistent drop in home advantage.

## Experiment

Estimate a regularized intercept and slope for the log odds of a home win using only prior game dates within the same season. Reset to the original model each season. Keep the same penalties for both leagues. Refitting on earlier results moved the mean confidence for those 51 WHL favorites down to 65.5%. Across all 346 current WHL games the number correct stayed at 195. Over both evaluation seasons the adjusted forecast lost six picks in each league.

| League | Original correct | Recalibrated correct | Original Brier | Recalibrated Brier |
| --- | ---: | ---: | ---: | ---: |
| WHL | 717 / 1,128 | 711 / 1,128 | 0.22167 | 0.22168 |
| NHL | 1,052 / 1,847 | 1,046 / 1,847 | 0.24085 | 0.24082 |

Keep the adjustment offline. Reproduce with the backend environment and verified private V4 archive.

```bash
python -m scripts.confidence_audit "$HOME/.local/share/sportpredictor/v4/models/20261214"
```
