import pandas as pd
import pytest

from scripts.forecast_audit import analyze, join, pool, simultaneous


def sample():
    return pd.DataFrame(
        {
            "year": 2025,
            "game_date": pd.date_range("2025-09-01", periods=80),
            "home_win": [0, 1] * 40,
            "v4": 0.40,
            "linked": 0.8,
            "season": 0.9,
        }
    )


def test_agreement_and_missing_v3_have_separate_denominators():
    data = sample()
    data["v3_current"] = 0.61
    data.loc[:10, "v3_current"] = float("nan")
    frame = pool(data)
    result = analyze(frame)
    assert result["same"]["games"] == 0
    assert result["different"]["games"] == 80
    assert result["high"]["correct"] == 40
    assert result["vs_replayed_v3"]["games"] == 69
    assert result["vs_replayed_v3"]["simultaneous"]["pool"]["delta"] == 0
    frame.loc[2, "home_win"] = 1
    with pytest.raises(ValueError, match="Mismatched"):
        join(data, frame, ["pool"])
    data.loc[0, "v4"] = float("nan")
    with pytest.raises(ValueError, match="Invalid"):
        pool(data)


def test_weekly_uncertainty_is_paired_and_reproducible():
    data = sample()
    data["same"] = data.v4
    assert simultaneous(data.iloc[:2], "v4", ["same"]) is None
    assert simultaneous(data, "v4", ["same"])["same"] == {"delta": 0.0, "high": 0.0, "low": 0.0}
    one = simultaneous(data, "v4", ["linked"])
    many = simultaneous(data, "v4", ["linked", "same"])
    assert many["linked"] == one["linked"]
    assert many["same"]["low"] < 0 < many["same"]["high"]


def test_confidence_groups_are_fixed_by_v4():
    data = sample()
    data.loc[:3, "v4"] = [0.45, 0.55, 0.7, 0.8]
    result = analyze(pool(data))["v4_subgroups"]
    assert result["close"]["games"] == 2
    assert result["close"]["correct"]["v4"] == 2
    assert result["close"]["correct"]["linked"] == 1
    assert result["home"]["games"] == 2
    assert result["home"]["expected_home"]["v4"] == pytest.approx(0.75)


def test_window_results_stay_on_full_sample_with_incomplete_v3():
    data = pool(sample())
    data["v3_current"] = data.v4
    data.loc[:10, "v3_current"] = float("nan")
    data["poisson"] = data["goal_pool"] = data.v4
    data["full"] = data["three"] = data["six"] = data["decay"] = data.season
    result = analyze(data)
    assert result["windows"]["full"]["games"] == 80
    assert result["vs_replayed_v3"]["scores"]["goal_pool"]["games"] == 69
    assert "poisson" in result["simultaneous"]
    data.loc[0, "decay"] = 1.2
    with pytest.raises(ValueError, match="Invalid window"):
        analyze(data)
