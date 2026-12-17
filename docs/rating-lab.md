# NHL and WHL model comparisons

This is a retrospective comparison using the private December 14, 2026 archive. Both recent seasons have already appeared in earlier studies. Keep every regular-season winner including overtime or shootout decisions. Use no features from the target date or later. Refit separately for each league before each season. Freeze the existing V4 references and the production app. Do not promote from this study.

## Decisions before the first run

- Compare matched V4 features with logistic regression, the tree component and the 2-to-1 blend. Measure Elo alone and remove it from otherwise identical fits. Use the previous season and linked models as competitive controls.
- Test alternative win and goal-margin ratings, uncertainty, head-to-head surprises and momentum in both leagues. For the NHL also test power-play versus even-strength production, shot quality adjusted for score and venue, and shot volume. Compare simple single estimators first.
- Screen new models on 2015–16 through 2021–22. Require at least V4 accuracy, lower average log loss and lower Brier score. Choose the highest accuracy among qualifiers, breaking ties by lower log loss then name. Keep that choice for the 2022–23 through 2024–25 check and for 2025–26 through December 14, 2026. Report failures as well as gains. List results of further searches separately.
- Compare training choices on identical games using per-game correctness differences, resampling whole weeks and accounting for the number of variants in each table. Also review each season and losses on changed picks. Run a second check that picks the model anew each season from previous test seasons only.
- Treat even a successful retrospective check as a candidate for pregame validation. Repeated research on these seasons can inflate apparent performance. Do not replace any already recorded prediction.

## Research behind the tests

[Holý and Černý (2026 preprint)](https://arxiv.org/abs/2604.09143) describe updating ratings with a log-likelihood gradient. We tested a margin-category likelihood alongside ordinary Elo. [Wong and Shinki (2026)](https://doi.org/10.1515/jqas-2025-0150) motivate measuring opponent-specific deviations. [Glickman and Jones (2025)](https://doi.org/10.1146/annurev-statistics-040722-061813) review dynamic paired comparisons. Our implementations are adaptations.

[Noel, da Fonseca and Soares (2024)](https://doi.org/10.2478/ijcss-2024-0001) motivate comparing short-term trends to means. [Riccardi, Campbell and Paul (2026)](https://doi.org/10.3384/ecp221007) examine the home advantage at different strengths. Their within-game findings motivate separate historical estimates of power play and even-strength performance. Neither finding guarantees improved winner picks with our existing features.

Official statistics provided by [Western Hockey League](https://leaguestat.com), powered by [HockeyTech](https://hockeytech.com). NHL inputs include NHL GameCenter and [MoneyPuck.com](https://moneypuck.com/data.htm). Private research only.

## Results on December 17, 2026

The first five groups cover 179 configurations in the NHL and 146 in the WHL. Counting distinct probability series to ten decimal places and excluding the respective V4 baselines gives 177 and 144. Starting with game histories from 2007–08, the replays compare 14,047 NHL and 8,184 WHL games over twelve seasons. All reported deltas below are counts of correct winners relative to V4.

| NHL method | 2015–21 / 8,264 | 2022–24 / 3,936 | 2025–26 / 1,847 | Recent accuracy | Recent log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| V4 blend | 0 | 0 | 0 | 56.96% | 0.67424 |
| Original Elo alone | −111 | −75 | −44 | 54.58% | 0.68772 |
| Logistic regression without Elo | −2 | +3 | −7 | 56.58% | 0.67405 |
| Logistic regression with Elo | −8 | 0 | +7 | 57.34% | 0.67407 |
| Boosted trees alone | −60 | −13 | −14 | 56.20% | 0.67581 |
| Slower Elo, logistic regression | +11 | +17 | +16 | 57.82% | 0.67428 |
| Slower Elo, linear support-vector machine | +16 | +15 | +13 | 57.66% | 0.67411 |
| K 10, 50% retention, linear support-vector machine | +10 | +15 | +21 | 58.09% | 0.67409 |
| Linked opponent ratings, linear support-vector machine | −1 | +15 | +21 | 58.09% | 0.67385 |
| K 10, 75% retention, logistic regression | +27 | +21 | +12 | 57.61% | 0.67479 |

Years refer to season start years. The last period covers 2025–26 and 2026–27 through December 14. On identical inputs the NHL logistic model beat the blend by seven recent games, but trailed it by one over twelve seasons. On identical logistic fits keeping Elo gained 14 recent NHL picks. Pure Elo was much worse. In the WHL, the logistic model with Elo tied the one without it at 717 of 1,128 and trailed the blend by three. Across all twelve seasons WHL logistic beat the blend by 14.

The WHL app uses the V3 stack with five-, ten- and fifteen-game windows, rating context and a goal-margin branch. V4 is private. Its NHL reference weights logistic regression twice as heavily as boosted trees and its WHL reference uses a single logistic fit. All comparisons here use the respective V4 reference. No WHL challenger matched or improved accuracy while improving both probability scores in all three periods. The recent leader, quadratic discriminant analysis with standard features, picked 728 instead of 717 but lost 35 across all seasons and worsened recent log loss from 0.63099 to 0.64346.

### Selection and uncertainty

The first screen's overall NHL winner used slow Elo with adjusted shot credit and special teams. It gained 44 in screening but lost six in the check and two recently. Its probability scores improved. The WHL winner used linked ratings to forecast a softened victory margin. It gained 15 early but lost 13 and two thereafter. Reselecting each season from 2022 onward using every available prior replay year gave 3,434 of 5,783 NHL games versus V4's 3,438. In the WHL it gave 2,161 of 3,372 versus 2,175. Chasing the previous winner failed in both leagues.

I chose the slower Elo support-vector machine for an exploratory private NHL trial. It won the early screen within the alternative-estimator group and improved all three metrics in all three periods. It gained 44 picks over twelve seasons, with gains in nine seasons. Its recent 43 corrections and 30 regressions gave a net 13. Log loss fell from 0.674237 to 0.674108 and Brier score from 0.240850 to 0.240776. The simultaneous 95% range for its change in accuracy spans −1.78 to +3.19 percentage points. The two recent leaders each gained 21 and their ranges span roughly −1.35 to +3.62 points. All are compatible with no benefit.

The slower update is equivalent to K about 9.55. Changing only that value to 10 moved probabilities by 0.038 percentage points on average and flipped eight picks, all favorably. The result illustrates why the largest recent count is a fragile guide. Each interval resamples whole calendar weeks together for all methods 5,000 times, using the 95th percentile of the largest absolute deviation in that league and period. It does not cover unrecorded experiments, selecting periods or model development on previously inspected seasons.

### What 100 games can tell us

The primary changed 470 of 14,047 winners. In 467 of those games, V4 put the favorite at 52.5% or below. This includes all 73 recent changes. Among the 323 such close games in the recent period, V4 got 166 right and the trial model got 179. They agreed on all other 1,524 games. This cutoff describes the replay after examining the results. It is not a selection rule.

Take consecutive non-overlapping groups of 100 in archive order from the start of the replay, dropping the last 47 games for this comparison. The median was three disagreements. The candidate beat V4 in 61 blocks, tied in 35 and lost in 44. Short checkpoints help spot operational problems but can easily miss a real difference or exaggerate it. The dashboard recalculates the grouping from the first game of each selected period.

### Why league accuracies differ

Across the 12 replay seasons V4 put a favorite at 70% or higher in 941 of 14,047 NHL games and 2,411 of 8,184 WHL games. The favorites won 729 and 1,867 respectively, nearly identical rates. Using five fixed bins of favorite confidence, the distribution of games across bins contributes 5.38 percentage points and the within-bin win rates contribute −0.18 to the 5.20-point WHL advantage. Using logistic regression in both leagues gives 4.94 and 0.27 points. This symmetric decomposition averages the leagues' win rates to weight the differences in bin shares, and vice versa. It depends on the probabilities and bin definitions.

An independent descriptive check uses only final results. Within each season take each team's first 30 games and its next 30, including only clubs with at least 60. Across ten qualifying seasons the correlation of win rates between blocks was 0.43 for 313 NHL team-seasons and 0.67 for 221 WHL team-seasons. First-block standard deviations were 11.4 and 15.2 percentage points respectively. Across all twelve seasons, one-goal games accounted for 41.8% of NHL and 36.1% of WHL games. The schedules differ and opponents share results. These patterns suggest that WHL team differences were easier to identify. They do not establish a maximum achievable accuracy.

## Implementation details and further evidence

The [NHL travel study by Bourgon and colleagues (2026)](https://pubmed.ncbi.nlm.nih.gov/41612815/) motivated the schedule check. The [2026 football study on forecasting expected goals](https://www.mdpi.com/2076-3417/16/19/9573) prompted a separate experiment with shot-quality forecasts as intermediate targets. These are our own hockey adaptations. The papers do not validate our forecasts.

- **Ratings.** V4 starts teams level, adds 35 Elo points for home ice, uses K 20, and retains half the previous rating each season. The margin alternative uses an ordered logistic score with cut points −1.4, −0.7, 0, 0.7 and 1.4 for a win or loss by one, two or at least three goals. Other alternatives use approximate uncertainty updates, decayed head-to-head prediction errors, and the difference between each club's prior three-game slopes and means. A secondary sensitivity study crosses seven K values, five offseason retention values and two estimators.
- **NHL contexts.** The first V4 archive matched 22,031 MoneyPuck.com games. An additional 34 lacked usable time for the new rate calculations. Require 20–65 minutes at five-on-five, positive power-play time when producing positive expected goals, and reciprocal team, date and situation records. Update rates from 21,997 matches after observing the result. Keep all games for scoring. Test score-, venue- and flurry-adjusted quality, shot credit, shot attempts, danger, special teams and finishing. Approximate travel by the previous home market and the scheduled host's time zone, with a simple acclimation assumption. Neutral sites and flight details are unavailable.
- **Estimators.** Compare 11 alternatives on three input sets per league. These include penalized logistic regression, discriminant analysis, a linear support-vector machine, splines, polynomial and approximate kernel features, an eight-unit neural net, randomized trees and a goal-margin regression. Standardize only on the training data. The support-vector probability applies the logistic function to twice the signed decision score. This is a fixed conversion and is evaluated for calibration alongside accuracy.
- **Training targets.** Use ridge regression to predict clipped margins, shots and alternative measures of strength of victory. Discount one-goal wins in one version. Include all-situation and five-on-five expected goals in the NHL. Learn a final logistic conversion from forecasts made using seasons before each training example. A game's observed shot quality never enters its own pregame inputs.
- **Follow-up with both leagues.** Separately test 16 additional configurations per league. Combine four feature families with independent slopes, shared slopes, partial sharing, or shared rest and schedule slopes only. Standardize within league using only past seasons. Maintain separate intercepts and league-specific statistics, with identically scaled within-league regularization. Verify that independent slopes reproduce separate fits. In all four families, full sharing worsened recent log loss in both leagues relative to the independent fit. The follow-up uses C = 0.1 and lightly penalized intercepts. The original logistic fit has C = 1 and an unpenalized intercept, so use the independent follow-up controls to isolate the effect of sharing. With standard inputs, full sharing reduced NHL winners from 1,059 to 1,042 and raised WHL winners from 719 to 722. Sharing only the schedule in the linked model produced 1,073 NHL winners versus 1,070 for its independent control, but trailed the independent control by 13 picks in screening. This follow-up did not change the original selection.

## Private NHL evaluation

The new trial at Home Lab release `525a3c1ec28ea926cd87cffc6ae4c4a56e43bed8` has a fixed primary, `slow__svm`. Its six other variants test K 10, the standard support-vector model, linked opponents, original logistic, logistic without Elo and K 10 logistic with 75% retention. The frozen coefficients reproduced all 14,047 historical predictions for each model to 1e-10, fitting through the previous season at every boundary. The prospective fit uses results through December 14, 2026. Its specification digest is pinned in `scripts/elo_trial.py`.

Read `leagues.nhl.elo_trial` in the daily report. Each eligible game needs an original V4 receipt, matching schedule snapshot and teams, previous-day cutoff, no unresolved earlier fixtures and a future scheduled start. Review two disjoint blocks of 100 as described in [the player trial](player-development.md). Review actual changed picks as well as total sample size. The first eight trial games had identical winner choices between V4 and the primary. These can test probability quality but cannot establish an accuracy difference. Production WHL stays on its existing path and no NHL model was published.

## Reproduction

Use the backend environment with the verified private snapshot. Choose a fresh copy of the root with no previous research output directories of these names. Preserve the original evidence. The dashboard is a standalone aggregate file with no player or individual game records.

```bash
set -e
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$HOME/.local/share/sportpredictor/v4"
(cd "$root" && sha256sum --check --quiet manifest-20261216.sha256)
out="$root/research"
python -m scripts.rating_lab "$root" "$out/ratings-01"
python -m scripts.nhl_situations "$root" "$out/situations-01"
python -m scripts.single_estimators "$root" "$out/estimates-01"
python -m scripts.training_targets "$root" "$out/targets-02"
python -m scripts.elo_stress "$root" "$out/steps-01"
python -m scripts.rating_review "$root" "$out/combined-lab"
python -m scripts.elo_freeze "$root" "$out/elo-frozen"
python -m scripts.league_gap "$root" "$out/gap-01"
python -m scripts.shared_hockey "$root" "$out/shared-01"
python -m scripts.rating_dashboard "$out/combined-lab/report.json" "$out/gap-01/report.json" "$out/hockey-model-lab.html" --shared "$out/shared-01/report.json"
```
