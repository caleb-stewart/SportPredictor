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
