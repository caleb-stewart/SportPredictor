# How much scoring returned after the offseason?

Keep V4 unchanged. Weighting roster changes by prior scoring lost 20 WHL picks and gained three NHL picks in the pilot. The NHL result reversed direction between seasons. The experiment measures offense in previous appearances. It cannot identify a transfer, a temporary absence, defensive impact, ice time or a confirmed opening roster.

## Pilot results

The comparison covers 2025–26 and 2026–27 through December 14, 2026. Both teams had usable history in 989 of 1,128 WHL games and 1,629 of 1,847 NHL games. The other games kept their original probabilities. All comparisons below use the same eligible games in each league.

| Correct winners | WHL / 989 | NHL / 1,629 |
| --- | ---: | ---: |
| Frozen V4 | 626 | 926 |
| Count changes only | 620 | 924 |
| Weight lost scoring only | 603 | 928 |
| Weight losses and additions | 606 | 929 |
| Give newcomers the league mean | 613 | 928 |
| Learn the weight from earlier seasons | 613 | 926 |

For example, the Sabres and Avalanche each replaced the equivalent of 6.75 skaters in the 2026 opening sample. Based on the players involved, the estimated net change was −0.25 for Buffalo and +0.51 for Colorado in goals plus half-assists per standardized lineup. This calculation includes changes in appearance frequency.

- WHL lost 13 correct picks in 2025–26 and seven in the partial 2026–27 season with both losses and additions weighted. Among 108 changed picks, 44 corrected a miss and 64 introduced one. Log loss improved from 0.62998 to 0.62789 and Brier score from 0.22140 to 0.22076. Neither probability improvement was conclusive.
- NHL lost five picks in 2025–26 and gained eight in the partial 2026–27 season. Of 67 changed picks, 35 corrected a miss and 32 introduced one. Log loss changed from 0.67432 to 0.67410 and Brier score from 0.24091 to 0.24084.
- The 95% paired weekly intervals for the accuracy change against V4 were −3.74 to −0.20 percentage points in the WHL and −1.17 to +1.36 in the NHL. Against the count adjustment they were −3.21 to +0.50 and −1.07 to +1.50 respectively. Intervals use 5,000 paired calendar-week resamples. They do not correct for multiple comparisons or capture all correlations across a team's season. The evaluation years have been examined previously.
- For WHL the fitted weight was 0.092 for 2025–26 and 0.093 for 2026–27. The pilot lacked enough earlier NHL boxes to fit a 2025–26 weight. The 2026–27 NHL fit used 1,180 earlier games and chose zero. Both situations leave the NHL reference unchanged. The final archive can change the available training set.

## Eligibility and calculations

Use [the prior roster checks](offseason-study.md) and verify that assists do not exceed two per goal and individual points do not exceed the team's credited skater goals. In this pilot 4,998 of 5,039 boxes passed. The other 41 failed on lineup (10), shots (25) or goals (6). There were no additional assist failures, conflicting surnames or same-day repeat skater IDs. Verify input hashes and exact game, date, season and outcome alignment with the saved V4 forecasts. Sources include HockeyTech, NHL GameCenter and [MoneyPuck.com](https://moneypuck.com/data.htm).

1. For each team use the final 36 scheduled regular-season games of the prior year. Require at least 30 valid boxes for every prior club. Pool a player's goals plus half his assists across clubs in that league. Add 15 appearances at the league mean before calculating his per-appearance rate. Keep the leagues separate.
2. Compare the last eight games of the prior season with the opening three under the same team ID. Require six and two validated games respectively. Freeze the comparison after the third game. Both teams must have qualified before the forecast. A target game's box never informs its own prediction.
3. Convert each player's share of appearances in each window to a fraction of an 18-skater lineup. The smaller of the two amounts is retained. Weight the decreases and increases by prior player rates. Unseen additions receive 75% of the prior league average in the main test and 100% in a sensitivity test. The count comparison gives every departing slot the league mean and every incoming slot 75% of that mean. The departures-only version uses actual departing rates with all additions at 75%.
4. Add 0.30 times the home-minus-away scoring change to V4 log odds, halving the adjustment every 20 games after game three using average games played. These are exploratory assumptions. For the separate learned variant fit a nonnegative coefficient up to 0.90 by penalized log loss with prior standard deviation 0.30. Require 400 eligible games with both outcomes in earlier seasons. Never refit on the season being scored.

## Reproduction and storage

Run in the backend environment against a verified private backup with a fresh output directory.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$HOME/.local/share/sportpredictor/v4"
(cd "$root" && sha256sum --check --quiet manifest-20261216.sha256)
python -m scripts.skater_value_replay "$root" "$root/research/reproduce-value" \
  --inputs "$root/daily/20261214/skater-value/pilot/inputs.json"
```

The Home Lab pilot uses `ops/v4/offseason.sh skater-value pilot`. The [player study](player-history-study.md) runs `ops/v4/offseason.sh skater-value` after archive completion. The private backup preserves per-game predictions, team changes, fit weights, exclusions, paired comparisons, input digests and release commits under `daily/20261214/skater-value/{pilot,final}`. No provider requests or model promotions occur in this replay.
