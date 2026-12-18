from fastapi.testclient import TestClient

from main import app


def test_cache_only_anonymous_successful_hockey_reads():
    client = TestClient(app)
    res = client.get("/leagues")
    assert res.status_code == 200 and "X-Data-As-Of" in res.headers
    assert "stale-if-error=21600" in res.headers["cache-control"]
    for response in (
        client.get("/health"),
        client.get("/leagues", headers={"Authorization": "test"}),
        client.get("/leagues", headers={"Cookie": "anything=yes"}),
        client.get("/leagues/whl/predictions/next-slate?as_of_date=not-a-date"),
        client.post("/leagues"),
    ):
        assert "X-Data-As-Of" not in response.headers


def test_recover_errors_with_exact_query_only_and_expire(monkeypatch):
    from fastapi import FastAPI, HTTPException
    from api import league_cache

    api = FastAPI()
    snapshots = league_cache.LeagueSnapshots()
    api.middleware("http")(snapshots)
    status = 200
    clock = 0
    monkeypatch.setattr(league_cache, "time", type("Clock", (), {"monotonic": lambda: clock}))

    @api.get("/leagues/{league}/predictions/next-slate")
    def test_route(league: str):
        if status == 500:
            raise RuntimeError("database down")
        if status != 200:
            raise HTTPException(status)
        return {"league": league, "data": [1]}

    client = TestClient(api, raise_server_exceptions=False)
    path = "/leagues/nhl/predictions/next-slate?team_provider_id=12"
    original = client.get(path)
    assert original.headers["X-Data-Source"] == "live"
    for status in [503, 500]:
        cached = client.get(path)
        assert cached.status_code == 200 and cached.content == original.content
        assert cached.headers["X-Data-Source"] == "saved"
        assert cached.headers["X-Data-As-Of"] == original.headers["X-Data-As-Of"]
        assert cached.headers["Cache-Control"] == "no-store"
        assert client.get(path.replace("nhl", "whl")).status_code == status
        assert client.get(path.replace("12", "13")).status_code == status
        assert client.get(path, headers={"Authorization": "test"}).status_code == status
    status = 404
    assert client.get(path).status_code == 404
    clock = 901
    status = 503
    assert client.get(path).status_code == 503


def test_eviction_limits():
    from api.league_cache import LeagueSnapshots
    cache = LeagueSnapshots(budget=8)
    cache.remember("a", "now", b"1234", 900)
    cache.remember("b", "now", b"12345", 900)
    assert cache.fallback("a") is None and cache.size == 5
    cache.remember("b", "now", b"12", 900)
    assert cache.size == 2


def test_restart_restores_checked_slate_only_for_same_public_request(tmp_path):
    import datetime as dt
    import json

    from fastapi import FastAPI, HTTPException
    from api import league_store
    from api.league_cache import LeagueSnapshots

    path = "/leagues/nhl/predictions/next-slate"
    when = (dt.datetime.now(dt.UTC) - dt.timedelta(minutes=3)).isoformat()
    payload = {"games": [{"league_code": "nhl", "game_id": 41}]}
    league_store.save(tmp_path, (path, b""), when, json.dumps(payload).encode())
    api = FastAPI()
    api.middleware("http")(LeagueSnapshots(directory=tmp_path))
    status = 503

    @api.get("/leagues/{league}/predictions/next-slate")
    def read(league: str):
        if status != 200:
            raise HTTPException(status)
        return {"games": [], "recent_results": None}

    client = TestClient(api)
    for status in (503, 200):
        r = client.get(path)
        assert r.json() == payload and r.headers["X-Data-Source"] == "saved"
        assert r.headers["X-Data-As-Of"] == when
        assert r.headers["Cache-Control"] == "no-store"
        for other in (client.get(path.replace("nhl", "whl")), client.get(path + "?team_provider_id=123"),
                      client.get(path, headers={"Cookie": "x=y"})):
            assert other.status_code == status and other.json() != payload
    status = 404
    assert client.get(path).status_code == 404


def test_snapshot_integrity_and_original_ttl(tmp_path):
    import datetime as dt
    import json
    import pytest
    from api import league_store as store

    key = ("/leagues/nhl/predictions/next-slate", b"")
    now = dt.datetime.now(dt.UTC)
    data = b'{"games":[],"recent_results":{"games":[{"league_code":"nhl","is_final":true}]}}'
    store.save(tmp_path, key, now.isoformat(), data)
    for invalid in (data.replace(b"nhl", b"whl"), data.replace(b"true", b"false"), b'{"games":[]}'):
        with pytest.raises(ValueError):
            store.save(tmp_path, key, now.isoformat(), invalid)
    assert store.load(tmp_path, key) == (now.isoformat(), data)
    file = next(tmp_path.glob("*.snapshot"))
    for minutes in (-1, 16):
        timestamp = (now - dt.timedelta(minutes=minutes)).isoformat()
        file.write_bytes(json.dumps([key[0], timestamp]).encode() + b"\n" + data)
        assert store.load(tmp_path, key) is None
    file.write_bytes(json.dumps(["/leagues", now.isoformat()]).encode() + b"\n" + data)
    assert store.load(tmp_path, key) is None
    file.write_bytes(b"corrupted")
    assert store.load(tmp_path, key) is None
    assert len(store.READS) == 15
    assert store.valid(("/leagues/nhl/reports/daily", b"limit=365"), b"[]")
