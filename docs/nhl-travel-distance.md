# Distance between NHL games

[Research on 2013–20 NHL games](https://pubmed.ncbi.nlm.nih.gov/36319561/)
links distance and circadian changes to performance. Extend the
[earlier timing test](nhl-puck-drop.md) with great-circle distance.
Use [NHLScoreBot](https://github.com/NHLScoreBot/arenas) as a fixed
home-market proxy. Add [Vegas](https://en.wikipedia.org/wiki/T-Mobile_Arena),
[Seattle](https://en.wikipedia.org/wiki/Climate_Pledge_Arena) and
[Utah](https://en.wikipedia.org/wiki/Delta_Center) by NHL team ID.
The older rink locations only approximate metro areas. Neutral sites,
actual flights, hotels and returns home between games are unknown.

## Plan

Restart histories each season. Estimate route length from the previous
game to the scheduled home market. Compare direct distance and a route
via home when at least four days separate starts. Test five groups.

* Direct kilometers by rest category (consecutive days, two days, longer)
  and a consecutive-day trip over 1,000 km.
* Kilometers over seven days and distance load decaying by half every
  three days, under both travel assumptions.
* Consecutive road games up to six, road distance from home, and burden
  on the first game home after a trip.
* Eastward and westward distance and absolute north-south displacement
  per day of recovery.
* All of the above.

Use signed home minus away features. Leave the original probability
unchanged when either club has no game yet that season. Fit regularized
log-odds adjustments on earlier seasons only. Score all 14,096 games in
the archive, using the existing 2018–21 screen, 2022–24 check and 2025
onwards for reporting. Test independently on V4.1, twelve, opportunity
and the existing half adjustment. To advance require a screen selection
and gains in accuracy, log loss and Brier in both later windows.
Use simultaneous weekly intervals across all twenty comparisons.

## Results

All markets matched. There were 13,867 games with earlier dates for
both teams during the same season. No adjustment passed the screen.
These counts cover the 1,896 games since the start of 2025–26.

| Model | Original | Direct | Load | Trip | Direction | Joint |
|---|---:|---:|---:|---:|---:|---:|
| V4.1 | 1,089 | 1,083 | 1,092 | 1,093 | 1,084 | 1,094 |
| Twelve | 1,107 | 1,092 | 1,098 | 1,100 | 1,100 | 1,087 |
| Opportunity | 1,114 | 1,098 | 1,106 | 1,108 | 1,105 | 1,100 |
| Half adjustment | 1,111 | 1,098 | 1,105 | 1,110 | 1,113 | 1,104 |

The joint correction gained five recent V4.1 calls but lost 21 on the
screen and three in the intervening check. Its recent simultaneous 95%
interval was −0.75 to +1.28 percentage points. The opportunity load
correction gained eight and four calls on the earlier windows but had
worse screen log loss and lost eight calls recently. Keep all travel
adjustments out of the live trial. Reproduce with scripts.nhl_travel_distance
and the pinned teams.json under research/arena-input in the private V4 root.
