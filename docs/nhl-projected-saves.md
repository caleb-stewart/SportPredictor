# Use the improved goalie identity estimates with V4 save rates

The [official starter comparison](nhl-starter-projection.md) found that the new model predicts more starters correctly, but the shot-based skill estimates added little to the game forecasts. Test the change in the original projected save percentage when switching from the existing V4 rotation to the most probable starter or the probability-weighted starter. Use V4's earlier-game save rate with its existing shrinkage, pooling unrecognized and new goalies at that team's original forecast. Use no starter labels from today's boxes.

Compare changes in projected saves alone, each combined with the corresponding shot-based goalie estimate, and a joint model of all four features. Use the same previous-season regularized offsets, full-schedule comparisons, screening rules and simultaneous intervals as the [shot study](nhl-shot-context.md). Inputs include [MoneyPuck.com](https://moneypuck.com/data.htm) and the verified NHL goalie archive. All tests are exploratory.

## Results on December 19, 2026

| Predictor | Screen / 4,533 | Check / 3,936 | Recent / 1,847 | Recent log loss |
|---|---:|---:|---:|---:|
| V4.1 | 2,726 | 2,396 | 1,060 | 0.673907 |
| Weighted save change | 2,705 | 2,372 | 1,061 | 0.673868 |
| Most likely starter | 2,723 | 2,388 | 1,055 | 0.673959 |
| Weighted change plus shot estimate | 2,724 | 2,382 | 1,061 | 0.674269 |
| Most likely plus shot estimate | 2,729 | 2,382 | 1,053 | 0.674155 |
| Joint | 2,726 | 2,380 | 1,054 | 0.674296 |

The initially selected most likely starter plus shot estimate lost 14 winners in the check and seven in the recent comparison. The weighted save change picked 331/535 (61.87%) in the partial season after 730/1,312 in 2025–26. Its pooled improvement over V4.1 was one winner, with a simultaneous weekly 95% interval of −0.99 to +1.10 percentage points. Better estimates of who starts have yet to establish enough improvement in predicting the winner. Do not promote.

For reproduction, run python -m scripts.nhl_projected_saves with the private root and a fresh output directory. The files are the [shot study](nhl-shot-context.md) inputs and the pinned private NHL V4 bundle. No actual starter for the target game enters the estimates.
