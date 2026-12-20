# A prospective comparison using forecasts already collected at home

## Design

The [exploratory combination](nhl-split-strategy.md) used several components available only in historical experiments. Use exactly the nine deployable components available in timestamped private receipts. These are V4.1, V4, independent goals, linked schedule, season form, slow Elo SVM with K 10 and 50% carry, linked SVM, the single regulation estimator and the joint penalty estimator. The last two have their own pregame trials. This is a new model. Do not transfer the 14-model replay results to it.

Fit the regularized convex logistic blend on prior seasons as in the disagreement study. Compare the blend on every game to using it only on disagreement. When all nine agree, test unchanged V4.1 and the joint UTC schedule adjustment at half and full weight on log odds. Select from these four strategies using the 2018–19 to 2021–22 screen with the same accuracy, log loss and Brier requirements and tie breaks. Report 2022–25 and the recent 1,847 games through December 14, counting every game. Always retain the pooled plus full-timing rule as a separate exploratory private pregame test, regardless of the initial screen, because it motivated this study. Freeze its weights using only pre-2026–27 seasons and the prior game history through December 14.

Start the new prospective cohort with the December 20, 2026 03:00 UTC game. Require observation of each component before issuance. Wait for all inputs through the last pregame observation window, then keep V4.1 if a component is missing. Record incomplete inputs and missing forecasts, retaining all verified games in the denominator. No public writes and no added NHL requests. Data include NHL GameCenter, [jjerlee](https://huggingface.co/datasets/jjerlee/nhl-analytics) and [MoneyPuck.com](https://moneypuck.com/data.htm).

## December 20 replay

| Model | Screen / 4,533 | Check / 3,936 | Recent / 1,847 | Recent log loss | Partial 2026–27 / 535 |
|---|---:|---:|---:|---:|---:|
| V4.1 | 2,726 | 2,396 | 1,060 | 0.673907 | 326 |
| Pooled | 2,731 | 2,399 | 1,068 | 0.673842 | 329 |
| Unanimous unchanged | 2,731 | 2,399 | 1,068 | 0.673834 | 329 |
| Half timing | 2,730 | 2,398 | 1,069 | 0.672919 | 330 |
| Full timing | 2,733 | 2,386 | 1,073 | 0.672427 | 330 |

The screen selected pooled. The recent simultaneous weekly interval on the gain was −0.44 to +1.30 percentage points for pooled and −0.16 to +1.57 for full timing. There were 220 split decisions. Record the selected pooled method and the prespecified full timing comparison on future games. No promotion.

## Running the private comparison

Use python -m scripts.nhl_live_combination with the private V4 root and a new destination. The script checks the two live formulas against the full partial-season replay. Reproduce twice before transferring the checksum-pinned combination.json. Install a clean archive of scripts, services and ops/v4 under ~/.local/share/sportpredictor/combination-worker on the Home Lab, with the spec in its root and current pointing at that release. Use the sportpredictor-nhl-combination service and timer. The worker reads existing receipts and runs one local read-only schedule query every five minutes.

Keep the first complete matched forecast 10–70 minutes before scheduled start. With under 20 minutes remaining and more than ten, explicitly record the reference fallback for unavailable secondary inputs. Missing V4.1 means no receipt. Unmatched finals count against the schedule score. Store immutable picks and schedule snapshots and read latest.json under daily/20261214/nhl-combination-trial. Hashes and issuance times allow offline verification. The timer can be disabled independently of website operations. This version ends at the July 2027 season boundary.

## Independent off-host verification

The local backup can run scripts.nhl_verify_receipts as a post-step.
It opens the newest completed backup manifest and the frozen private
research/live-combination-01/combination.json. For every trial receipt
in that manifest it checks the original schedule hash, eligibility,
source identities and issue times, then recomputes both probabilities.
A missing input at issuance may exist later. A fallback still requires
ineligible or missing inputs at issuance and the original reference
probability. A mismatch fails the service after the backup has been
saved. This verifies reproducibility of the stored records. It cannot
prove an external provider's timestamp or the machine's clock.

Install the scripts and services directories from a clean Git archive
under ~/.local/share/sportpredictor/receipt-verifier/COMMIT and point
current there. Place ops/v4/verify-nhl-receipts.conf in the local
systemd user drop-in directory for sportpredictor-v4-backup.service.
Reload user units and check the journal after a manual backup. To
remove the check, remove just that drop-in and reload user units.
