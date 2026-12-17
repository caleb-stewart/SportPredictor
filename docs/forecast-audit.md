# Comparative hockey forecast audit

The interactive local report compares model families on matched regular-season games. Choose WHL or NHL, a season, and the private V4 or historical V3 reference. The report contains aggregate results only and runs offline. No page makes network requests or changes forecasts.

## Findings

The [player trial](player-development.md) uses prior-season skater scoring and updates projected lineups throughout each season. The [linked ratings](schedule-strength.md) adjust for past opponents. The [season model](season-replay.md) emphasizes results since the most recent offseason. Equal probability pooling averages V4, the season model and the linked model. Its rule uses no fitted weights. The [goal model](goal-replay.md) estimates scoring rates separately for each team. The goal average gives equal weight to that probability and the original logistic control.

| Comparison | WHL | NHL |
| --- | ---: | ---: |
| V4 across all recent games | 717 / 1,128 | 1,052 / 1,847 |
| Season model | 727 / 1,128 | 1,055 / 1,847 |
| Linked opponent ratings | 714 / 1,128 | 1,068 / 1,847 |
| Rolling lineup with age | 723 / 1,128 | 1,056 / 1,847 |
| Rolling lineup without age | 723 / 1,128 | 1,057 / 1,847 |
| Goal model | 722 / 1,128 | 1,063 / 1,847 |
| Goal average | 721 / 1,128 | 1,065 / 1,847 |
| Equal probability pool | 720 / 1,128 | 1,052 / 1,847 |
| Pool where all three agree | 699 / 1,085 | 983 / 1,691 |
| Pool where components disagree | 21 / 43 | 69 / 156 |

These are exploratory results from 2025–26 and 2026–27 through December 14. Selecting games with pooled confidence at least 60% gave WHL accuracy of 68.7% on 683 games and NHL accuracy of 64.1% on 657. In the partial WHL season the same group fell to 97 of 172, or 56.4%. The subset percentages cannot replace all-game performance. Agreement alone does not establish confidence.

V4 assigned the home side a 45–55% probability in 665 NHL games. Linked opponents picked 364 of those correctly against 348 for V4. This accounts for all 16 net additional winners. On the WHL's 236 close games, the season model picked 132 and the age-based lineup model picked 128 against 123 for V4. These groups explain the changes retrospectively. The cutoff was chosen after seeing results and should not be used to switch models.

The [training window comparison](training-windows.md) holds pregame features fixed. The WHL season model gained ten picks using all history compared with training on the prior three seasons. The linked NHL model gained eleven. Both also improved probability scores. This comparison always uses every game in the selected period, even when the main table is restricted to the games with V3 forecasts.

## Completed box scores

On December 17 the Home Lab finished the original 7,095 regular-season box scores. The skater checks accepted 4,458 of 4,471 NHL and 2,594 of 2,624 WHL records. The first failed check was shots for 25 games, goals for eight and lineup for ten. Keep all 43 for inspection. The [shot sensitivity check](shot-consistency.md) found little effect on the current WHL overconfidence. No same-day identity conflicts appeared. Both leagues' final development predictions and model specifications matched the pilot byte for byte. The separate [offseason study](offseason-study.md) changed the NHL relative turnover result from 1,052 to 1,050 winners. The pilot is preserved.

A [longer-history replay](earlier-player-seasons.md) now includes 2023–24 in both leagues. Adding that year to the rolling skater correction trained from 2024–25 left the NHL at 1,053 correct with V4 and 1,057 with the season model. The WHL dropped from 725 to 716 with V4 and from 727 to 725 with the season model. The two still earlier seasons did not meet the training coverage threshold at this checkpoint. Extra seasons can be archived and tested separately without forcing their inclusion in training.

## Historical comparison

The historical [V3 comparison](hockey-history-replay.md) has 15 fewer games per league due to the prior-game requirement. Linked NHL ratings scored 1,059 of 1,832 against 1,025 for the V3 replay. Its individual weekly interval barely cleared zero. The simultaneous 95% range across this table spans −0.25 to +3.96 percentage points. On 1,113 matched WHL games, rolling lineups with age scored 715 against the V3 replay's 710. Its simultaneous interval spans −1.77 to +2.67 points. The WHL app's actual picks require the separate prospective comparison.

## Uncertainty and scope

For each main model table, sample whole calendar weeks with replacement 5,000 times using the same draw for all models. Estimate a common interval radius as the 95th percentile of the largest absolute deviation from an observed paired accuracy change across that table. Recalculate for the selected league, reference and period. The ranges do not cover the full sequence of previous model experiments, repeated season inspection or every dependency across weeks. They provide a guard against drawing a conclusion from a single winning column. With the goal models included, the intervals against V4 are −0.35 to +2.09 percentage points for the linked NHL ratings and −0.36 to +2.13 for the WHL season model. Keep collecting the disjoint future blocks.

## Reproduce

Use the backend environment and a verified private archive. The season replay directory should contain the archived development and evaluation CSVs from `scripts.season_replay` under a separate folder per league. The other inputs come from the backed-up `development/pilot`, `strength/final`, `goals/final` and `windows/final` snapshots plus the frozen baseline V3 predictions. Results are pinned to the original trial so additional imports cannot quietly change the comparison.

```bash
umask 077
root="$HOME/.local/share/sportpredictor/v4"
(cd "$root" && sha256sum --check --quiet manifest-20261216.sha256)
python -m scripts.forecast_audit "$root" "$root/research/paired-audit-copy"
```

Open `forecast-audit.html` in the output directory. Retain the adjacent hashes, metrics and per-game files outside the repository. Official statistics provided by [Western Hockey League](https://leaguestat.com), powered by [HockeyTech](https://hockeytech.com). NHL research includes NHL GameCenter, NHL skater reports and [MoneyPuck.com](https://moneypuck.com/data.htm).
