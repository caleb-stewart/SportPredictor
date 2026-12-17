# Sensitivity to disputed shot counts

The [completed archive](forecast-audit.md) contains 25 games where one or both goalie groups faced more shots than the other team recorded. The difference reached two shots in the NHL and ten in the WHL. Of the 18 WHL discrepancies, three were in 2023–24 and 15 were in 2026–27. All seven NHL discrepancies occurred in 2026–27. These are the first failed checks. Ten other WHL boxes failed lineup checks, nine with 15 skaters on one side and one with 23 on both sides. Eight more had a goal discrepancy. Keep the inputs and flags pending independent verification.

## Did these records change subsequent forecasts?

Hold each season's fitted V4 estimator fixed. Compare the original shot margins with two scenarios. Raise each team's shot total to at least the sum faced by opposing goalies, or skip the fast and slow shot updates for both teams on the disputed date. Apply changes after the game and carry the resulting team histories forward. Keep goals, goalie features and other signals fixed. Verify the original shot ratings over all 37,897 games and the 2,975 recent V4 probabilities within 1e-10. None of these retrospective changes rewrites any archived game or verifies what the provider displayed before a later forecast.

| Scenario | Correct | Log loss | Brier | Largest probability change |
| --- | ---: | ---: | ---: | ---: |
| WHL V4 | 717 / 1,128 | 0.630994 | 0.221673 | — |
| WHL raise to goalie totals | 715 / 1,128 | 0.630895 | 0.221634 | 2.60 pp |
| WHL skip disputed updates | 719 / 1,128 | 0.630403 | 0.221411 | 2.73 pp |
| NHL V4 | 1,052 / 1,847 | 0.674237 | 0.240850 | — |
| NHL raise to goalie totals | 1,052 / 1,847 | 0.674211 | 0.240837 | 0.78 pp |
| NHL skip disputed updates | 1,053 / 1,847 | 0.674247 | 0.240853 | 1.89 pp |

All changes in winner picks occurred in the partial 2026–27 season. For the [46 WHL home favorites](confidence-audit.md) with V4 probability at least 70%, the mean changed from 75.47% to 75.41% or 75.36%. Each scenario picked the home team in every one of those games and got 27 correct. These discrepancies explain little of the overconfidence. The original source of the differences remains uncertain. Do not automatically replace either total.

## Reproduction

Use the backend environment with the verified private snapshot and final development manifest. Outputs include per-game changes and shot gaps in the order of home then away team shots.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$HOME/.local/share/sportpredictor/v4"
python -m scripts.shot_consistency "$root" "$root/research/shot-copy"
```

Official statistics provided by [Western Hockey League](https://leaguestat.com), powered by [HockeyTech](https://hockeytech.com). NHL inputs include NHL GameCenter, goalie reports and [MoneyPuck.com](https://moneypuck.com/data.htm).
