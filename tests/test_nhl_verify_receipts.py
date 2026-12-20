import datetime as dt
import hashlib
import json

import pytest

from scripts import nhl_verify_receipts as verifier
from scripts.nhl_combination_trial import BEGIN, create
from scripts.nhl_consensus import MODEL, SPEC, save
from services.nhl_combination import NAMES


def test_archived_fallback_recomputed_and_corruption_fails(tmp_path, monkeypatch):
    now = BEGIN - dt.timedelta(minutes=15)
    game = dict(game_id=17, game_date="2026-12-19", league_id=4, home_team_id=1, away_team_id=2,
                scheduled_time_utc=BEGIN.isoformat(), status="Scheduled", provider_final=False,
                provider_pending_final=False, home_goal_count=None, away_goal_count=None)
    daily = tmp_path / verifier.DAILY
    folder = tmp_path / verifier.TRIAL
    folder.mkdir(parents=True)
    (daily / "online-picks").mkdir()
    record = dict(game, issued=now.isoformat(), model=MODEL, spec=SPEC, features_through="2026-12-18",
                  probabilities=dict.fromkeys(NAMES[:5], .52))
    save(daily / "online-picks/nhl-17.json", record)
    spec = dict(names=NAMES, through="2026-12-14", history={}, weights=[1/9]*9, timing=[0.]*20)
    source = json.dumps(spec).encode()
    monkeypatch.setattr(verifier, "DIGEST", hashlib.sha256(source).hexdigest())
    raw = json.dumps([game]).encode()
    digest = hashlib.sha256(raw).hexdigest()
    save(folder / (digest+".json"), {"rows": raw.decode()})
    pick = dict(create(daily, game, spec, [game], now), schedule=digest)
    save(folder / "pick-17.json", pick)
    manifest = "\n".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(tmp_path)}"
                         for f in folder.iterdir())
    assert verifier.verify(tmp_path, source, manifest) == {"fallback_FileNotFoundError": 1}
    for changed in [dict(pick, full=.51), dict(pick, base_version="other"),
                    dict(pick, issued=BEGIN.isoformat())]:
        with pytest.raises(ValueError):
            verifier.verify_pick(daily, spec, changed, raw)
    with pytest.raises(ValueError, match="digest"):
        verifier.verify_pick(daily, spec, pick, raw+b" ")
    save(folder / "pick-17.json", dict(pick, full=.5), True)
    with pytest.raises(ValueError, match="changed"):
        verifier.verify(tmp_path, source, manifest)
