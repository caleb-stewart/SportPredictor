# Can a change of shooters or goalies help the NHL forecasts?

## Design recorded before fitting

Use the same [MoneyPuck.com](https://moneypuck.com/data.htm) shots, game checks, earlier-season shot regression and full-schedule evaluation as the [shot context comparison](nhl-shot-context.md). Estimate individual finishing and goalie performance from goals minus shot probability, divided by the sum of Bernoulli variances plus a prior precision. This is a single Newton step from zero in a logistic model with shot log odds as an offset. Use log-odds prior standard deviations of 0.25 for shooters and 0.10 for goalies. Positive goalie effects mean better prevention. Retain 70% of a player's evidence each offseason, following players across trades. Unknown IDs have zero effect.

Project the next team's shot opportunities from the most recent 5 and 20 validated games. Use only earlier dates. Weight by expected scoring variance per game to express the effect in goals. Include a projected goalie rotation based on each team's first goalie facing a shot in the last ten validated games. Downweight the previous starter to a quarter of their weight on consecutive dates. This is an estimate of the next starter, never a lookup from the target box.

Compare finishing, goalie quality, estimated rotation, recent changes from the longer window, and a joint model. Apply the shot context study's selection, fallbacks, weekly intervals and independent check windows unchanged. Keep V4.1 on the website during this work. The aim remains at least 62% on all games with independent pregame verification.
