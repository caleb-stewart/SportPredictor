# Updating probabilities from earlier prediction errors

## Decisions before running the comparison

Use the same games and frozen V4 probabilities as the league replay. The fixed comparison averages the four probabilities from V4, linked opponent ratings, independent goal counts and season form. Adaptive weights start equally and update by the log likelihood of completed earlier dates, discounting older evidence by half every 365 days. Temper likelihood updates by half to limit the effect of correlated games. Test a second adaptive rule that learns which candidate wins disagreements, with smaller updates to avoid large changes from a single winner.

Test residual corrections on V4 and the equal average separately. Adjust the home edge and the strength of favorites using a discounted regularized logistic update on previous dates. Separately test a team offset for persistent over- or underprediction, shrinking toward zero during the offseason. Compute the full day's probabilities before any updates.

Screen on 2015–16 through 2021–22, ranking methods that match or improve V4 winner count and improve both probability losses by correct count, log loss, then name. Check the selected method on 2022–23 through 2024–25, then on 2025–26 and 2026–27 through December 14. Report every candidate and resample whole weeks with a common 95% interval across the family. Previous studies have inspected all these seasons. Treat every result as exploratory. Do not promote a model from retrospective performance.

## December 18 reproduction

The NHL likelihood update selected on 2015–22 improved winner count by 9 on that screen, by 10 on 2022–25 and by 8 on the 1,847 recent games through December 14. Recent results improved from 1,052 to 1,060 correct (56.96% to 57.39%). Brier score fell from 0.24085 to 0.24070 and log loss from 0.67424 to 0.67391. The simultaneous weekly 95% interval for the accuracy change was −0.63 to +1.50 percentage points. The WHL equal average with a team correction gained 7 on the screen, then lost 12 and 3 on the next two blocks. It scored 714 of 1,128 recently. Keep both established model decisions. NHL expected goals come from [MoneyPuck.com](https://moneypuck.com/).

Run scripts.online_hockey_replay as a Python module with the private V4 root and a new output directory. Run scripts.freeze_online_nhl with that root and a new JSON path. A second run on the devbox matched both reports, the source manifest and the frozen weights byte for byte. Retain the private spec outside Git.

The separate preview worker uses the frozen weights through December 14 and updates only from earlier verified dates. Its timer follows the existing private schedule snapshot every ten minutes. The worker has no network or database access. The private daily/20261214/online-picks directory retains each first forecast and an evolving latest.json comparison of matching, confirmed NHL finals. The app export contains only V4 probabilities and fixture metadata. Preview estimates are experimental and excluded from published accuracy. Re-evaluate the private comparison on independent games before any promotion. The season cutoff is July 1, 2027.

On the Home Lab install the clean commit with the V4 worker image ID in IMAGE and the verified specification in nhl-spec.json under preview-worker/current. Run ops/v4/previews.sh and check sportpredictor-previews.service and its timer. The API reads only the atomic reports/model-previews/v4.json export. Disable the timer and move that export outside the serving directory to withdraw previews.
