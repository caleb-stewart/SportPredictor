# Estimating penalty risk against the next opponent

## Forecast design

Can a club draw penalties against a disciplined opponent? Use the [audited penalty definitions](nhl-discipline.md). Model noncoincident two-minute calls in regulation with separate attacking (drawn) and defending (committed) effects. Include two-minute bench penalties. Divide calls into obstruction, physical contact, and other. Compare forecasts from the two directions of the matchup, including a difference in predicted opportunities. A club's drawn rate is measured from calls against its opponents.

Use a Poisson log intensity for each side comprising an intercept for home or away, that team's propensity to offend and the other team's tendency to draw calls. Initialize at three minors per side (1.5 obstruction, 0.75 contact and 0.75 other). Update intercepts by 0.002 times the prediction error and team effects by 0.02 times the prediction error with 2% per-game decay. Regress team effects halfway to zero over the summer. Forecast a full date before considering any outcomes. Keep the previous discipline study's five game minimum, season-based regression, screening and evaluation.

Test the expected opportunity difference, separate committed and drawn ratings, predicted opportunities by type, and a combined penalty correction. Also test the predicted difference as a fixed 0.09 log odds shift per extra opportunity. Retain all V4.1 forecasts where data are insufficient. Require agreement between archive and Home Lab counts by type before considering a live trial. All historical comparisons are exploratory. Data from NHL GameCenter, [jjerlee](https://huggingface.co/datasets/jjerlee/nhl-analytics) and [MoneyPuck.com](https://moneypuck.com/data.htm).
