# Prospective NHL opportunity trial

Freeze the twelve-input rule with the combined penalty opportunity
correction from the [delay test](nhl-opportunity-delay.md) before the
December 21 slate. This is a separate private experiment after selecting
a promising result in this season's historical data. Do not replace the
nine-member fallback or change any active prediction rules.

Include every NHL regular season game dated December 21, 2026 through
June 30, 2027. Compare winners including overtime and shootouts. Count
missing receipts as errors for all candidates. Report paired Brier
scores, coverage, fallback counts and corrected picks alongside accuracy.
Compare the full method to V4.1, nine and twelve on the same games.
Use the end of the regular season as the planned review. Require at
least 62% overall, a weekly 95% lower confidence bound of at least 62%,
evidence of improved accuracy versus V4.1, and no worse Brier before
recommending it as reliable. Do not combine this with historical games
to reach the target.

Use earlier seasons for all fitted weights. Prepare expected penalties
and five-on-four rates from completed games only. Carry the team and
event inputs from the private expanded archive. Exclude detailed shot
data from the supplementary freshness requirement. For a valid
nine-member receipt and fresh inputs, publish a private receipt 10–70
minutes before puck drop. In the last 18 minutes allow fallback to the
nine or the verified V4.1 forecast if necessary. Never fill after the
deadline. Preserve every receipt even if a start time later changes.

## Operations

On the research host the opportunity preparation timer runs at 10:40 and
11:40 UTC after expanded preparation. It reads the existing verified team
archive and schedule and pulls aggregate penalty information via a
read-only Home Lab query. It rechecks both probabilities on all 584 games
before saving new inputs. The interaction with the favorite is linear in
log odds, so the packet stores a constant and slope alongside the three
extra inputs. Verify hashes of the archive and daily copy on the Home Lab.

Deploy a clean git archive of scripts, services, core, schemas, db and
ops/v4 on both hosts under opportunity-worker. Add the private
live-combination-01/combination.json and reduced-01/report.json to the
Home Lab worker. The independent sportpredictor-nhl-opportunity timer
checks every two minutes. Its results live in daily/20261214/nhl-opportunity-trial.
The research host backup drop-in verify-opportunity.conf checks packet
and source hashes and recomputes issued predictions. Disable both
opportunity timers and remove only this drop-in to retire the trial.
Preserve the private evidence and the existing trials.

## Reliability review

The [NHL schedule](https://www.nhl.com/news/nhl-releases-2026-27-regular-season-schedule)
contains 1,344 regular season games. The frozen archive contains the
first 584 game IDs without gaps. Expect 760 further games, requiring at
least 472 correct for the point target. Reconcile any change in fixtures
before drawing a conclusion. Include finals missing a valid receipt as
errors, including games that lack a scheduled time. Never count a
fallback as a distinct opportunity model forecast in the coverage report.

At each backup, compare verified receipts against a read-only schedule.
Store the snapshot, manifest identifier and results privately. Always
report incomplete coverage. After eight calendar weeks use 10,000
whole-week resamples and report the central 95% interval and paired
difference against V4.1. Require the Wilson lower bound to pass too,
as a safeguard when weekly counts have little variation. Separately
report changes on the games with full inputs. Check improvement in that
group too so fallback performance alone cannot qualify the model.
Early reports are descriptive. Nothing in this review deploys a model.

Install review-opportunity.conf alongside the verifier on the research
host after staging the committed review under opportunity-review/current.
It uses the most recent verified backup and an independent read-only
schedule query. The report and immutable snapshots live in
research/opportunity/review. The review requires at least 62% among
full-input forecasts as well as more V4.1 errors fixed than introduced
on those games. A positive paired interval means its lower bound exceeds
zero. Inspect the official schedule if games disappear or IDs change.
The 760-game target is conditional on the announced schedule.

## Reading a backup during a game

The evidence section shows all backed-up picks, graded picks, aligned
game IDs awaiting a verified final, and IDs no longer aligned with the
schedule. Orphans remain listed separately. The legacy verified_receipts
field counts only paired finals. A pick waiting for its result contributes
neither a win nor a loss. A final with missing evidence counts as a loss.
The schedule can be newer than the backup. Check the manifest time.

The targets section separates the raw accuracy threshold of 472 wins
from the minimum 498 wins for the Wilson lower bound on 760 games.
Neither target alone passes the review. The weekly and paired criteria,
coverage checks and probability scores above still apply. A required
fraction above one indicates an unreachable threshold.
