# Projecting NHL penalties from individual players

## Plan before scoring

The [opportunity trial](nhl-opportunity-trial.md) predicts penalty
frequency by club. Can we anticipate changes when skaters change teams
or gain ice time? Use the [player archive](nhl-team-depth.md) from
[SportsDataverse](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/nhl_player_boxscores),
[jjerlee play records](https://huggingface.co/datasets/jjerlee/nhl-analytics)
and [SportsDataverse events](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/nhl_pbp_lite)
on the last two dates. Retain the original reference forecasts including
[MoneyPuck.com](https://moneypuck.com/data.htm) inputs.

Include regulation two-minute calls except coincident minors as in
the opportunity study. Check counts against the pinned game archive.
Separate the player assessed and the opponent drawing each penalty.
Do not assign missing credits, bench calls or goalie penalties to
a skater. Project rates per 1,000 seconds with 30 prior units at
0.13 taken and 0.11 drawn, a one-year half-life and identity carried
across trades. Project skater minutes from the most recent three or
twelve eligible club appearances this season, rescaling total deployment
to 18,000 seconds. Require at least three appearances per club.
Skip missing data in updates. Use earlier dates only.

Test the effect on held-out penalty forecasts before interpreting
winner gains. Fit regularized linear corrections to the original count
errors using the projected rate of the offending side and the opponent
draw rate. Center the inputs and fit on earlier seasons only. Compare
short, long and short minus long. Use 500 previous games minimum and
a ridge penalty of 200 after scaling. Compare the same adjustments
on the four existing winner forecasts using regularized offsets for
home minus away penalty exposure and total change. Also test all
three together, and the uncalibrated home minus away player rates.
Use all games and preserve the original forecast when ineligible.
Select under the [score simulation](nhl-scoring-process.md) protocol
with 20 comparisons. This is an exploratory exercise only.

## Results

Retain 79,373 minors, including 75,774 credits against eligible skaters
and 71,307 eligible draws. Omit game 2026020577 from player updates.
Two Ottawa minors at 19:32 of the third period appear in the event feed
but the archived count is two lower. The original penalty labels stay
unchanged. The recent period has 1,788 eligible matches out of 1,896.

| Score | Screen | Check | Recent | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|
| Original penalty mean squared error | 1.85629 | 1.81960 | 1.83012 | 1.79459 | 1.90993 |
| Change in deployment | 1.85789 | 1.81879 | 1.82707 | 1.79221 | 1.90539 |
| Opportunity correct | 2,718 | 2,381 | 1,114 | 747 | 367 |
| With change in deployment | 2,719 | 2,393 | 1,104 | 736 | 368 |
| With player rates | 2,726 | 2,373 | 1,100 | 746 | 354 |

The screen selected player rates for opportunity and half, the change
for V4.1 and no change for twelve. All selected changes lost winners in
both later periods. The recent simultaneous 95% interval for the selected
opportunity change was −1.89 to +0.41 percentage points. The change in
deployment improved recent penalty counts and got one more winner this
season but lost eleven last season. Do not promote.

Reproduce with python -m scripts.nhl_skater_penalties using the private
V4 root and a fresh destination.
