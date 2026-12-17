# NHL and WHL model comparison plan

This is a retrospective comparison using the private December 14, 2026 archive. Both recent seasons have already appeared in earlier studies. Keep every regular-season winner including overtime or shootout decisions. Use no features from the target date or later. Refit separately for each league before each season. Freeze the existing V4 references and the production app. Do not promote from this study.

## Decisions before the first run

- Compare matched V4 features with logistic regression, the tree component and the 2-to-1 blend. Measure Elo alone and remove it from otherwise identical fits. Use the previous season and linked models as competitive controls.
- Test alternative win and goal-margin ratings, uncertainty, head-to-head surprises and momentum in both leagues. For the NHL also test power-play versus even-strength production, shot quality adjusted for score and venue, and shot volume. Compare simple single estimators first.
- Screen new models on 2015–16 through 2021–22. Require at least V4 accuracy, lower average log loss and lower Brier score. Choose the highest accuracy among qualifiers, breaking ties by lower log loss then name. Keep that choice for the 2022–23 through 2024–25 check and for 2025–26 through December 14, 2026. Report failures as well as gains. List results of further searches separately.
- Compare training choices on identical games using per-game correctness differences, resampling whole weeks and accounting for the number of variants in each table. Also review each season and losses on changed picks. Run a second check that picks the model anew each season from previous test seasons only.
- Treat even a successful retrospective check as a candidate for pregame validation. Repeated research on these seasons can inflate apparent performance. Do not replace any already recorded prediction.

## Research behind the tests

[Holý and Černý (2026 preprint)](https://arxiv.org/abs/2604.09143) describe updating ratings with a log-likelihood gradient. We will test a margin-category likelihood alongside ordinary Elo. [Wong and Shinki (2026)](https://doi.org/10.1515/jqas-2025-0150) motivate measuring opponent-specific deviations. [Glickman and Jones (2025)](https://doi.org/10.1146/annurev-statistics-040722-061813) review dynamic paired comparisons. Our implementations are adaptations.

[Noel, da Fonseca and Soares (2024)](https://doi.org/10.2478/ijcss-2024-0001) motivate comparing short-term trends to means. [Riccardi, Campbell and Paul (2026)](https://doi.org/10.3384/ecp221007) examine the home advantage at different strengths. Their within-game findings motivate separate historical estimates of power play and even-strength performance. Neither finding guarantees improved winner picks with our existing features.

Official statistics provided by [Western Hockey League](https://leaguestat.com), powered by [HockeyTech](https://hockeytech.com). NHL inputs include NHL GameCenter and [MoneyPuck.com](https://moneypuck.com/data.htm). Private research only.
