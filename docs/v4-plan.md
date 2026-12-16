# V4 implementation plan

1. Preserve the December 14 evaluation snapshot and add a private, resumable archive on Docker Ubuntu. Mirror it on the devbox. Store source, scope, retrieval time and SHA-256. Reject mismatched or truncated data. Use provider bulk reports, bounded serial requests and persisted cooldowns. Never retry an access denial or change identities to evade limits.
2. Fit the same six-feature ratings baseline separately per league. Compare opponent-adjusted shot quality from the MoneyPuck.com bulk download and projected goalie strength using prior NHL appearances. Test season carryover, form and schedule fatigue in both leagues. Do not use a game's actual starter to predict that game. Missing optional observations must leave a usable baseline.
3. Select with development seasons through 2024–25. Rank by winner accuracy and check log loss, Brier score and coverage. Replay the previously examined 2025–26 and partial 2026–27 seasons once for comparison. Treat them as retrospective evidence. Preserve all picks including low-confidence games.
4. Freeze the selected models and record private, timestamped forecasts for unseen matchups. Compare with the baseline on the same games before changing production. Leave published models, minimum accuracy thresholds and historical picks untouched. Future work includes timestamped lineup reports and travel if the first results justify further data collection.

## First run on December 16, 2026

Implemented steps 1–3 and recorded the first private forecasts for step 4. Models used regular-season games through December 14. The archive and model bundles live outside the application on both the Home Lab and the devbox under `~/.local/share/sportpredictor/v4`. SHA-256 verification matched all 1,100 files on both machines. The live API, its database and its model pointers were unchanged. No recurring job was installed.

### Sources and checks

- The frozen [baseline](hockey-history-replay.md) covers 23,377 NHL and 14,520 WHL games starting in 2007–08. The WHL includes the 167 recovered HockeyTech results.
- The [NHL goalie report](https://www.nhl.com/stats/goalies) supplied 50,146 goalie appearances over 20 seasons. Retain every source page. Use goalie updates for 23,290 games after validating dates, starter counts, shots, saves and goals. A game's eventual starter is unavailable at forecast time. Estimate rotation strength from up to 12 prior starts, discount a goalie who played yesterday and shrink save rates using 400 prior shots at a 90% rate. No confirmed lineup or injury feeds were used.
- [MoneyPuck.com](https://moneypuck.com/data.htm) supplied the downloadable team game file for personal, non-commercial research. Credit MoneyPuck.com when showing results using these data. Check permission before any commercial use. Use all-situations and five-on-five expected goal margins from 22,031 matched games. Verify reciprocal teams, dates, goals and expected goals, allowing a shootout decision. These are retrospective data with possible revisions. Vintage snapshots were unavailable. Inconsistent or missing optional data skip that update without removing the game from evaluation.
- Each provider is queried serially. The collector checks SHA-256 on cache hits and writes individual compressed pages before their metadata. It doubles spacing on transient failures, honors Retry-After, persists the next allowed request time and stops on long waits, repeated failures or access denial. Rerun after cooldown. A complete second run reused 512 NHL pages and one MoneyPuck.com file with zero provider requests. Restore corrupt files from the other machine. Keep the original dated snapshot if a corrected dataset is needed.

### Evidence

Each league has a separate model. Refit at each season boundary and update team state only from earlier dates. The six-feature baseline exactly reproduced the previous per-game probabilities within 1e-10. The challenger was chosen by pooled accuracy in 2015–16 through 2024–25, then log loss and Brier score to break ties. The NHL blend combines logistic regression and shallow boosted trees with weights 2 to 1. The WHL combined model includes faster-changing team form, power play and faceoff ratings. The older WHL data can contain default faceoff values.

| League | Candidate | Development | 2025–26 | 2026–27 through Dec 14 | Combined evaluation | Log loss | Brier |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NHL | Ratings baseline | 59.34% | 54.95% | 60.00% | 1,042/1,847 (56.42%) | 0.67483 | 0.24115 |
| NHL | V4 blend | 59.91% | 55.49% | 60.56% | 1,052/1,847 (56.96%) | 0.67424 | 0.24085 |
| WHL | Ratings baseline | 64.84% | 67.14% | 56.65% | 721/1,128 (63.92%) | 0.63255 | 0.22219 |
| WHL | V4 combined | 64.91% | 66.75% | 56.36% | 717/1,128 (63.56%) | 0.63099 | 0.22167 |

The 95% paired weekly bootstrap interval for the accuracy change was −0.43 to +1.66 percentage points in the NHL and −1.65 to +0.95 in the WHL. Both include zero. The previously examined evaluation seasons provide exploratory comparisons. The NHL logistic model using all features scored 57.34% and the WHL special-teams and faceoff variant scored 64.36%. These are retrospective findings. The preselected challengers remain frozen.

For picks with at least 60% model probability the NHL challenger won 405/633 (64.0%) and the WHL challenger won 471/683 (69.0%). These subsets are smaller and differ across models. They do not replace all-game promotion gates. The first prospective batch has six NHL and seven WHL games. The forecasts were made before scheduled starts, using the December 14 cutoff for both slates. No December 15 results entered the forecasts for December 16.

## Reproduction and settlement

Use a private working directory, the committed backend environment and trusted local model bundles. Reuse the frozen baseline input CSVs and prior picks from the preserved copy. Save a fresh run in a separate root so first forecasts and model checksums stay fixed. The first study is a fixed two-season benchmark. Extending it to a new evaluation period requires updating the frozen baseline and comparison years together.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$HOME/.local/share/sportpredictor/v4"
(cd "$root" && sha256sum --check --quiet manifest-20261216.sha256)
for source in nhl moneypuck; do
  python -m scripts.archive_hockey_v4 "$root" --through 2026-12-14 --source "$source" --rps 1
done
for league in whl nhl; do
  python -m scripts.train_hockey_v4 "$root" --through 2026-12-14 --league "$league" --output "$root/replay/$league"
done
```

The initial training outputs were stored under `models/20261214/{whl,nhl}`. The replay directory above is for independent verification. Run the export in an environment connected to the live database and use the resulting schedule on the modeling host. For first issuance the mode was `record`, which refuses started, scored or pending fixtures and preserves each first pick. For scoring, refresh the export and run the following commands.

```bash
python -m scripts.shadow_hockey_v4 export --through 2026-12-14 > "$root/schedule-latest.json"
python -m scripts.shadow_hockey_v4 evaluate --root "$root" --through 2026-12-14 --schedule "$root/schedule-latest.json"
```

The evaluator requires provider-confirmed finals with unchanged team IDs, game date and a start after issuance. The sample is too small to decide promotion. Next expand prospective coverage with a daily incremental results sync, timestamped goalie announcements and a WHL-specific early-season study. Keep tracking accuracy, log loss, Brier score and coverage on the same games.
