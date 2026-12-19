# Test discipline using fields available on the Home Lab

The [play-by-play comparison](nhl-possession.md) suggests a possible benefit to prior penalty histories. The Home Lab already retains NHL GameCenter penalty summaries for the 2026–27 season. Those lack zone information. Compare official records to the overlapping play log before using them for a prospective study.

## Plan before fitting

Include regulation minor penalties lasting two minutes, excluding seconds when both teams get one. Track minors committed and drawn by the opponent, obstruction (tripping, hooking, holding or interference) and penalties listing a drawn-by player. Retain all game IDs including games with no qualifying penalties. Compare the total rate, the difference of rates committed and conceded, the breakdown including obstruction and drawn-by, and half of the breakdown correction. Use the original 10 and 40 game half-lives and previous season fitting rules from the possession comparison. Choose a candidate on 2018–22 by correct count then log loss among options with both probability scores improved and accuracy at least V4.1. Check the following three seasons and the most recent 1,847 games separately. Keep the full schedule. Only a pregame validation could justify a release. The archived records are from [jjerlee](https://huggingface.co/datasets/jjerlee/nhl-analytics), NHL GameCenter and the V4.1 reference includes [MoneyPuck.com](https://moneypuck.com/data.htm).

## Results

The two archives agreed exactly on every counted feature for both teams in all 535 comparable games. The simple total improved recent log loss to 0.673294 from 0.673907 and picked 1,070 winners out of 1,847. The simultaneous weekly interval for accuracy change was −0.60 to +1.69 percentage points. It gained 15 in 2025–26 yet lost five in 2026–27. The initial screen retained V4.1. None of the alternatives earned a switch.

| Model | Screen / 4,533 | Check / 3,936 | Recent / 1,847 |
|---|---:|---:|---:|
| V4.1 | 2,726 | 2,396 | 1,060 |
| Total | 2,717 | 2,391 | 1,070 |
| Net | 2,732 | 2,397 | 1,060 |
| Breakdown | 2,716 | 2,402 | 1,063 |
| Half | 2,717 | 2,394 | 1,065 |

The command python -m scripts.nhl_discipline takes the private V4 root and a new result directory. Use the saved research/units/schedule.json, the original read-only export from ops/v4/nhl-schedule.sh penalty-audit. Never overwrite this snapshot on new game days. The regular schedule query still defaults to its original date range and columns.
