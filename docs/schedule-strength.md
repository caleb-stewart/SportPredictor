# Strength of schedule and NHL pregame comparison

Keep the published models and private V4 probabilities unchanged. The linked NHL ratings merit a prospective check. A 16-game gain over V4 includes a change of estimator. The closest controlled comparisons yielded smaller gains. The WHL had three fewer correct picks and remains offline for this experiment.

## How ratings work

Each club has a goal margin, shot margin and win indicator estimate. Clip margins to four goals and 22 shots and subtract home baselines of 0.25 goals, 1.5 shots and 0.54 wins. Begin with zero means and diagonal variance 1/12 in game-noise units. A linear update tracks how much information a result provides about both clubs and their earlier opponents. For example, when a former opponent keeps winning, that can raise the estimated strength of teams that played it. The independent version discards the off-diagonal covariance after each date.

All games on a date are priced before any update from that date. Add variance 0.0016 per appearance. Halve inherited means each season and carry a quarter of the covariance plus diagonal variance 1/16. Fit each classifier before the target season on all older seasons. Keep rest, schedule, recent form and league-specific inputs the same. Verify the standard logistic fit against all 22,231 archived logistic probabilities within 1e-10.

## Results

The development window runs from 2015–16 through 2024–25. The retrospective evaluation covers 2025–26 and the partial season through December 14, 2026. NHL inputs include NHL results, goalie reports and [MoneyPuck.com](https://moneypuck.com/data.htm). WHL results came from HockeyTech.

| NHL model | Development / 12,200 | Evaluation / 1,847 | Evaluation log loss | Brier |
| --- | ---: | ---: | ---: | ---: |
| V4 blend | 7,309 | 1,052 | 0.67424 | 0.24085 |
| V4 features with logistic regression | 7,301 | 1,059 | 0.67407 | 0.24077 |
| Independent ratings with logistic regression | 7,301 | 1,059 | 0.67418 | 0.24084 |
| Linked ratings with logistic regression | 7,316 | 1,068 | 0.67404 | 0.24078 |
| Original and linked ratings together with logistic regression | 7,326 | 1,047 | 0.67339 | 0.24045 |
| Linked ratings with the V4 blend | 7,251 | 1,054 | 0.67438 | 0.24094 |

The linked logistic model gained 13 NHL picks in 2025–26 and three in 2026–27. Its paired calendar-week 95% accuracy interval against V4 was −0.11 to +1.82 percentage points. Against the standard logistic model the interval was −0.38 to +1.30. The variant using both original and linked features passed the development accuracy and probability screen but lost five recent picks. Linked ratings alone failed the NHL development probability screen. Treat the additional blend checks and the choice of future comparison as exploratory. No interval adjusts for trying multiple variants.

In WHL development the linked version improved from 4,580 to 4,583 correct in 7,056 games. It fell from 717 to 714 in the 1,128 later games. The combined feature set tied 717.

## Reproduce and verify

Use the verified backend environment and a fresh private destination.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$HOME/.local/share/sportpredictor/v4"
(cd "$root" && sha256sum --check --quiet manifest-20261216.sha256)
python -m scripts.strength_replay "$root" "$root/research/strength-copy"
```

The Home Lab command `ops/v4/offseason.sh strength` stores per-game predictions, source hashes, fitted coefficients and the comparison under `daily/20261214/strength/final`. The worker verifies the pinned NHL model digest, waits for an unscored pregame V4 pick with matching schedule snapshot, verifies the original probability, and skips unresolved history. Features for all variants come from the same fixture and earlier results. Inspect `leagues.nhl.strength_trial` in the private daily report. The worker preserves the first prediction in `strength-trial` and excludes mismatched starts or results. Use the [existing prospective review criteria](season-replay.md) and compare the logistic controls alongside V4. No WHL schedule-strength forecasts are issued.
