# Earlier player seasons and rolling projections

The additional importer targets 1,496 WHL and 2,624 NHL regular-season boxes in 2021–22 and 2022–23. Input schedules are checksum-pinned. Original archives, completion markers, trial coefficients and published picks remain separate.

## Operations

The Home Lab release is `~/.local/share/sportpredictor/earlier-worker/current`. The timer `sportpredictor-earlier.timer` starts a bounded attempt at second 27. Each provider is eligible after its 2023–26 queue empties. The shared lock, access-denial stops, cooldowns, per-game retry limits, 18-game per league cap and live timer exclusion windows still apply. While the original queue runs, stop initiating calls at second 51. Check `daily/20261214/earlier/latest.json` for failed and remaining records. Review quarantined cases before treating the archive as complete. The six-hour backup includes both earlier and current archives. Stop the timer to pause and start it to resume.

The separate `scripts/development_source.py --warmup` collector supplies two earlier years of season summaries. Reuse its validated cached pages. The earlier replay uses 2019–20 and 2020–21 to estimate player development for 2021–22 and 2022–23 only. These unusually short seasons can influence estimates. For subsequent seasons keep the original player projection window. No record from a target season informs the preseason fit.

## Comparison

Calculate a team's projected scoring from prior player seasons and the previous eight games, as in the [development study](player-development.md). This time allow a rolling lineup as soon as there is sufficient recent evidence, including teams without prior opening continuity. The sample therefore differs from the original pilot. Compare against both V4 and the [season model](season-replay.md), refitting the season model before every target year. Match earlier player corrections to each team's baseline log odds.

Only previous seasons with at least 90% validated boxes are available for fitting the game correction. This rule never uses the target year's eventual coverage to decide a forecast. Require at least 400 eligible training games. Short training starts in 2024–25 and long training starts in 2021–22. The report lists actual included years for each fit. Compare both with an age-free control and retain original probabilities on missing lineups.

At the first snapshot the WHL long fit added 2023–24, with the earlier two years still incomplete. It scored 716 of 1,128 games with V4 against 725 in the shorter fit and 717 without adjustment. Season-model totals were 725, 727 and 727 respectively. Both NHL windows still used the same training seasons. They scored 1,053 of 1,847 games with V4 and 1,057 with the season model, against 1,052 and 1,055 respectively without adjustment. Treat all results as retrospective. The complete-archive replay is required to judge the additional seasons. No result automatically changes the live research trial.

## Reproduction

The initial run uses `ops/v4/offseason.sh earlier pilot`. When both archives are complete the Home Lab runs `ops/v4/offseason.sh earlier` and stops work on successful publication. Check `daily/20261214/earlier-study/{pilot,final}` for per-game results, training years, report, input manifest and commit. Reproduce in a fresh private folder using the backend environment.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$HOME/.local/share/sportpredictor/v4"
(cd "$root" && sha256sum --check --quiet manifest-20261216.sha256)
python -m scripts.earlier_replay "$root" "$root/research/earlier-copy" \
    --inputs "$root/daily/20261214/earlier-study/pilot/inputs.json"
```

Official statistics provided by [Western Hockey League](https://leaguestat.com), powered by [HockeyTech](https://hockeytech.com). NHL research includes NHL GameCenter, NHL skater reports and [MoneyPuck.com](https://moneypuck.com/data.htm).
