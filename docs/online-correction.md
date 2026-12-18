# Updating probabilities from earlier prediction errors

## Decisions before running the comparison

Use the same games and frozen V4 probabilities as the league replay. The fixed comparison averages the four probabilities from V4, linked opponent ratings, independent goal counts and season form. Adaptive weights start equally and update by the log likelihood of completed earlier dates, discounting older evidence by half every 365 days. Temper likelihood updates by half to limit the effect of correlated games. Test a second adaptive rule that learns which candidate wins disagreements, with smaller updates to avoid large changes from a single winner.

Test residual corrections on V4 and the equal average separately. Adjust the home edge and the strength of favorites using a discounted regularized logistic update on previous dates. Separately test a team offset for persistent over- or underprediction, shrinking toward zero during the offseason. Compute the full day's probabilities before any updates.

Screen on 2015–16 through 2021–22, ranking methods that match or improve V4 winner count and improve both probability losses by correct count, log loss, then name. Check the selected method on 2022–23 through 2024–25, then on 2025–26 and 2026–27 through December 14. Report every candidate and resample whole weeks with a common 95% interval across the family. Previous studies have inspected all these seasons. Treat every result as exploratory. Do not promote a model from retrospective performance.
