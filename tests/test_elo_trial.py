import datetime as dt
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from scripts import elo_trial
from scripts.elo_freeze import coefficients, score
from scripts.single_estimators import fit_predict
from scripts.strength_trial import price


@pytest.mark.parametrize("svm", [True, False])
def test_frozen_scores_match_estimator(svm):
    gen = np.random.default_rng(1)
    frame = pd.DataFrame(gen.normal(size=(150, 3)), columns=["x", "y", "z"])
    frame["home_win"] = frame.x.gt(frame.y).astype(int)
    cols = ["x", "y", "z"]
    weights = coefficients(frame, cols, svm)
    if svm:
        np.testing.assert_allclose(
            fit_predict("slow__svm", frame, frame, cols), score(frame, weights), atol=1e-10, rtol=0
        )
    online = [price(row, {"model": weights})["model"] for row in frame.to_dict("records")]
    np.testing.assert_allclose(online, score(frame, weights), atol=1e-10, rtol=0)


def test_require_pinned_spec_and_skip_unresolved_history(tmp_path, monkeypatch):
    d = tmp_path / "rating-lab/elo-frozen"
    d.mkdir(parents=True)
    spec = {"through": "2026-12-14", "models": {elo_trial.PRIMARY: {}}, "primary": elo_trial.PRIMARY}
    raw = json.dumps(spec).encode()
    (d / "nhl-spec.json").write_bytes(raw)

    def run():
        return elo_trial.run(
            tmp_path, tmp_path, tmp_path, dt.date(2026, 12, 17), [], pd.DataFrame(), [101], "schedule"
        )

    with pytest.raises(ValueError, match="Unverified"):
        run()
    monkeypatch.setattr(elo_trial, "SPEC", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(elo_trial, "upcoming", lambda *a: pytest.fail("Unresolved"))
    assert run()["issued"] == 0
