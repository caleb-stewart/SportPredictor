# Season replay on December 16, 2026

The experiment used 23,377 NHL games and 14,520 WHL games through December 14. NHL inputs include expected goals from [MoneyPuck.com](https://moneypuck.com/data.htm) for private research. HockeyTech supplied WHL results. Archive revisions and prior examination of the two evaluation seasons make this retrospective evidence.

Each model refits at the start of each season, using only earlier seasons. The first candidate adds ratings that reset each season for goals, shots and wins, plus shooting and goals-prevented estimates shrunk toward league-average performance. They use team totals including shootout decisions, so they are proxies for finishing and stopping. The second adds road stretches, back-to-back venue changes and rematches inferred from the home team. It does not use measured distances. The third uses both sets. Each uses regularized logistic regression and the league's long-term ratings. NHL models include previous expected goals and goalie estimates. WHL models include special teams and faceoffs.

The development screen on 2015–16 through 2024–25 requires at least V4 accuracy and lower Brier score and log loss, then ranks by log loss. Only the NHL season model qualified. Its development accuracy was 59.92% against 59.91%. The WHL season model scored 64.77% against 64.91% and missed the probability criteria. Track that version as exploratory so a favorable retrospective result does not override its development outcome.

| League and candidate | Correct in 2025–26 and 2026–27 through Dec 14 | Accuracy | Log loss | Brier | Change vs V4 in correct picks | 95% paired weekly interval in percentage points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NHL V4 | 1052 / 1847 | 56.96% | 0.67424 | 0.24085 | 0 | — |
| NHL season | 1055 / 1847 | 57.12% | 0.67410 | 0.24083 | +3 | −0.92 to +1.22 |
| NHL schedule | 1064 / 1847 | 57.61% | 0.67461 | 0.24104 | +12 | −0.22 to +1.59 |
| NHL both | 1053 / 1847 | 57.01% | 0.67439 | 0.24096 | +1 | −0.94 to +1.05 |
| WHL V4 | 717 / 1128 | 63.56% | 0.63099 | 0.22167 | 0 | — |
| WHL season | 727 / 1128 | 64.45% | 0.62942 | 0.22085 | +10 | −0.09 to +1.76 |
| WHL schedule | 721 / 1128 | 63.92% | 0.63191 | 0.22196 | +4 | −1.07 to +1.79 |
| WHL both | 719 / 1128 | 63.74% | 0.62865 | 0.22054 | +2 | −0.80 to +1.16 |

The NHL schedule variant picked more winners on the evaluation seasons but performed worse in development and had worse probability scores. The WHL season model got 529 of 782 and 198 of 346 correct in the two seasons. All intervals include zero. The comparison is against V4, a private model. The active WHL app needs a separate prospective comparison.

## Decision rule

Keep the existing application gates. They require at least 60% overall holdout accuracy, at least 55% in each eligible season of 100 or more games and better Brier score and log loss than the historical home-win baseline. A private replay alone does not pass the production trainer's gates. At the 100-game lineup checkpoint, inspect paired changes in picks and probability quality, missing comparisons and starter substitutions. For a change justified by winner accuracy, look for a positive lower bound on the paired 95% interval against the relevant reference and no deterioration in Brier score or log loss. Confirm promising results in another untouched block before deployment. Examining many variants or repeatedly checking rolling results can produce a lucky winner.

## Reproduce privately

Run in the backend environment with a verified trusted archive and a fresh output directory. Preserve the first predictions and keep new fitted weights and per-game data outside Git.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$HOME/.local/share/sportpredictor/v4"
(cd "$root" && sha256sum -c --quiet manifest-20261216.sha256)
out=$(mktemp -d "$root/research/replay-XXXXXX")
for league in nhl whl; do
    python -m scripts.season_replay "$root/models/20261214/$league" "$out/$league"
    sha256sum "$out/$league/candidate.json"
done
```

Verify the candidate digests against `SPEC` in `scripts/season_trial.py`. The Home Lab worker expects the corresponding files at `daily/20261214/season/models/{nhl,whl}.json`. The existing verified backup covers the new private JSON files. Each future candidate needs its own version and directory.
