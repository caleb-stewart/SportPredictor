from __future__ import annotations

import datetime as dt
import logging

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from sqlalchemy import select

from core.config import settings
from db.models import ChlLeague
from db.session import SessionLocal
from services.data_backend import CHL_LEAGUES
from services.league_time import league_today
from services.model_compare import run_model_compare
from services.maintenance import record_scheduler_maintenance_success
from services.prediction_pipeline import (
    recompute_rolling_averages,
    run_upcoming_predictions,
    update_completed_games,
    upsert_upcoming_schedule,
)
from services.predictor import get_model_status
from services.training import promote_staged_model, train_and_maybe_promote

logger = logging.getLogger(__name__)

_scheduler: BackgroundScheduler | None = None


def _active_league_codes() -> list[str]:
    db = SessionLocal()
    try:
        rows = db.scalars(select(ChlLeague).where(ChlLeague.active.is_(True)).order_by(ChlLeague.code.asc())).all()
        if rows:
            supported = set(CHL_LEAGUES)
            active = [str(row.code).lower() for row in rows]
            ignored = sorted(set(active) - supported)
            if ignored:
                logger.warning("Ignoring active leagues unsupported by the CHL backend: %s", ignored)
            supported_active = [code for code in active if code in supported]
            if supported_active:
                return supported_active
    except Exception:  # noqa: BLE001
        logger.exception("Failed to load active leagues from chl_leagues; using defaults.")
    finally:
        db.close()

    return sorted(CHL_LEAGUES.keys())


def _run_db_job(fn):
    db = SessionLocal()
    try:
        fn(db)
    except Exception:  # noqa: BLE001
        logger.exception("Scheduled job failed: %s", fn.__name__)
    finally:
        db.close()


def _job_upcoming_schedule(db, league_code: str):
    today = league_today(league_code)
    targets = (today, today + dt.timedelta(days=1))
    rows = sum(upsert_upcoming_schedule(db, target, league_code=league_code) for target in targets)
    logger.info("%s upcoming schedule refreshed for %s (rows=%s)", league_code, targets, rows)


def _job_yesterday_updates(db, league_code: str):
    target = league_today(league_code) - dt.timedelta(days=1)
    rows = update_completed_games(db, target, league_code=league_code)
    logger.info("%s yesterday games refreshed for %s (rows=%s)", league_code, target, rows)


def _job_rolling(db, league_code: str):
    rows = recompute_rolling_averages(db, league_code=league_code)
    logger.info("%s rolling averages recomputed (rows touched=%s)", league_code, rows)


def _job_train(_db, league_code: str):
    details = train_and_maybe_promote(promote=False, league_code=league_code)
    logger.info("%s model training complete: %s", league_code, details)


def _job_promote(_db, league_code: str):
    details = promote_staged_model(league_code=league_code)
    logger.info("%s model promotion complete: %s", league_code, details)


def _job_predict_upcoming(db, league_code: str, *, refresh_schedule: bool = True):
    today = league_today(league_code)
    targets = (today, today + dt.timedelta(days=1))
    stats_by_date = [
        run_upcoming_predictions(db, target, league_code=league_code, refresh_schedule=refresh_schedule)
        for target in targets
    ]
    totals = {
        "predictions_written": sum(int(stats.predictions_written) for stats in stats_by_date),
        "skipped_games": sum(int(stats.skipped_games) for stats in stats_by_date),
    }
    logger.info("%s upcoming predictions done for %s: %s", league_code, targets, totals)
    try:
        checkpoint = record_scheduler_maintenance_success(
            db,
            league_code=league_code,
            run_date=today,
            totals=totals,
        )
        logger.info(
            "%s maintenance checkpoint advanced (run_id=%s to_date=%s)",
            league_code,
            checkpoint["run_id"],
            checkpoint["to_date"],
        )
    except Exception:  # noqa: BLE001
        logger.exception("%s failed to record maintenance checkpoint", league_code)


def _job_refresh_nhl(db):
    from services.nhl_client import NhlClient
    from services.nhl_ingest import nhl_writer_lock, update_nhl_completed_games, upsert_nhl_schedule
    from services.prediction_pipeline import _update_prediction_record_correctness

    today = league_today("nhl")
    with nhl_writer_lock(db) as acquired:
        if not acquired:
            logger.info("NHL refresh deferred while another NHL writer is running")
            return
        scheduled = completed = 0
        with NhlClient() as client:
            # The first requested week includes today and tomorrow. Recent
            # results are rechecked so a missed run can recover automatically.
            for target in (today, today + dt.timedelta(days=1)):
                scheduled += upsert_nhl_schedule(db, target, client=client)
            for days_ago in range(6, -1, -1):
                target = today - dt.timedelta(days=days_ago)
                completed += update_nhl_completed_games(db, target, client=client)
                _update_prediction_record_correctness(db, target, league_code="nhl")
        if completed:
            recompute_rolling_averages(db, league_code="nhl")
        if get_model_status(league_code="nhl").get("active"):
            _job_predict_upcoming(db, "nhl", refresh_schedule=False)
        else:
            record_scheduler_maintenance_success(
                db, league_code="nhl", run_date=today,
                totals={"schedule_rows": scheduled, "completed_games": completed},
            )
        logger.info("NHL feed refreshed date=%s schedule_rows=%s final_updates=%s", today, scheduled, completed)


def _job_weekly_compare(db, league_code: str):
    if not settings.weekly_compare_enabled:
        logger.info("weekly model compare disabled; skipping.")
        return

    status = get_model_status(league_code=league_code)
    if not status.get("active"):
        logger.warning("weekly compare skipped: no active model.")
        return
    candidate = str(status.get("model_version") or "")
    baseline = settings.weekly_compare_baseline_model_version.strip()
    if not candidate or not baseline:
        logger.warning("weekly compare skipped: candidate or baseline model version missing.")
        return
    if candidate == baseline:
        logger.info("weekly compare skipped: candidate equals baseline (%s).", candidate)
        return

    today = league_today(league_code)
    date_to = today - dt.timedelta(days=1)
    date_from = date_to - dt.timedelta(days=max(settings.weekly_compare_lookback_days, 30))

    result = run_model_compare(
        db=db,
        candidate_model_version=candidate,
        baseline_model_version=baseline,
        date_from=date_from,
        date_to=date_to,
        mode="frozen_replay",
        league_code=league_code,
    )
    logger.info("%s weekly model compare complete: %s", league_code, result)


def start_scheduler() -> BackgroundScheduler:
    global _scheduler

    if _scheduler and _scheduler.running:
        return _scheduler

    scheduler = BackgroundScheduler(timezone=settings.scheduler_timezone)

    for league_code in _active_league_codes():
        if league_code == "nhl":
            scheduler.add_job(
                lambda: _run_db_job(_job_refresh_nhl),
                trigger=IntervalTrigger(
                    minutes=max(15, int(settings.upcoming_prediction_refresh_minutes)),
                    timezone=settings.scheduler_timezone,
                ),
                id="nhl_feed_refresh",
                replace_existing=True,
                next_run_time=dt.datetime.now(dt.UTC),
                coalesce=True,
                max_instances=1,
            )
        else:
            scheduler.add_job(
                lambda lc=league_code: _run_db_job(lambda db: _job_upcoming_schedule(db, lc)),
                trigger=CronTrigger(hour=9, minute=0, timezone=settings.scheduler_timezone),
                id=f"{league_code}_upcoming_schedule",
                replace_existing=True,
            )
            scheduler.add_job(
                lambda lc=league_code: _run_db_job(lambda db: _job_yesterday_updates(db, lc)),
                trigger=CronTrigger(hour=9, minute=10, timezone=settings.scheduler_timezone),
                id=f"{league_code}_yesterday_updates",
                replace_existing=True,
            )
            scheduler.add_job(
                lambda lc=league_code: _run_db_job(lambda db: _job_rolling(db, lc)),
                trigger=CronTrigger(hour=9, minute=20, timezone=settings.scheduler_timezone),
                id=f"{league_code}_rolling_recompute",
                replace_existing=True,
            )
        scheduler.add_job(
            lambda lc=league_code: _run_db_job(lambda db: _job_train(db, lc)),
            trigger=CronTrigger(hour=9, minute=30, timezone=settings.scheduler_timezone),
            id=f"{league_code}_model_train",
            replace_existing=True,
        )
        scheduler.add_job(
            lambda lc=league_code: _run_db_job(lambda db: _job_promote(db, lc)),
            trigger=CronTrigger(hour=9, minute=40, timezone=settings.scheduler_timezone),
            id=f"{league_code}_model_promote",
            replace_existing=True,
        )
        if league_code != "nhl":
            scheduler.add_job(
                lambda lc=league_code: _run_db_job(lambda db: _job_predict_upcoming(db, lc)),
                trigger=IntervalTrigger(
                    minutes=max(15, int(settings.upcoming_prediction_refresh_minutes)),
                    timezone=settings.scheduler_timezone,
                ),
                id=f"{league_code}_predict_upcoming",
                replace_existing=True,
                next_run_time=dt.datetime.now(dt.UTC),
            )
        scheduler.add_job(
            lambda lc=league_code: _run_db_job(lambda db: _job_weekly_compare(db, lc)),
            trigger=CronTrigger(day_of_week="sun", hour=10, minute=0, timezone=settings.scheduler_timezone),
            id=f"{league_code}_model_weekly_compare",
            replace_existing=True,
        )

    scheduler.start()
    _scheduler = scheduler
    logger.info("APScheduler started with timezone=%s", settings.scheduler_timezone)
    return scheduler


def stop_scheduler() -> None:
    global _scheduler
    if _scheduler and _scheduler.running:
        _scheduler.shutdown(wait=False)
        logger.info("APScheduler stopped")
    _scheduler = None
