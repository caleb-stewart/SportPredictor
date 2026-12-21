import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from scripts.nhl_opportunity_trial import RULE, predict, trial
from scripts.nhl_opportunity_inputs import coefficients
from scripts.nhl_opportunity_delay import project, reduced

SPEC = dict(members=reduced.MEMBERS, weights={"2026":[1/12]*12})
EXTRA = dict(replace_slow_win=.57, slow_credit=.55, discipline=0., constant=-.05, favorite=.15)


def test_correct_unanimous_and_split_with_actual_base():
    nine = dict(inputs=dict.fromkeys(trial.nine.NAMES,.51), full=.57, route="unanimous")
    p, value, route = predict(nine, EXTRA, SPEC)
    assert p == .57 and route == "unanimous"
    assert value == pytest.approx(expit(1.15*logit(.57)-.05))
    p, value, route = predict(nine, dict(EXTRA, discipline=-1.), SPEC)
    mean = (10*logit(.51)+logit(.57)+logit(.55)-1)/12
    assert route == "split" and p == pytest.approx(expit(mean))
    assert value == pytest.approx(expit(1.15*mean-.05))
    with pytest.raises(ValueError):
        predict(nine, dict(EXTRA, constant=math.nan), SPEC)


def test_stale_shots_do_not_block_trial_but_stale_penalties_do():
    now = trial.stamp("2026-12-21T19:00:00Z")
    game = dict(game_date="2026-12-21", game_id=1, home_team_id=1, away_team_id=2,
                scheduled_time_utc=(now+dt.timedelta(minutes=45)).isoformat())
    packet = dict(day=game["game_date"], issued=now.isoformat(), through="2026-12-20",
                  games={"1":dict(game, values=EXTRA)},
                  coverage={k:dict(through="2026-12-19") for k in RULE.sources})
    assert trial.supplement(packet, game, now, RULE) == EXTRA
    packet["coverage"]["penalties"]["through"] = "2026-12-17"
    with pytest.raises(ValueError):
        trial.supplement(packet, game, now, RULE)


def test_linear_decomposition_matches_delayed_replay():
    n = 520
    frame = pd.DataFrame(dict(year=[2024]*260+[2025]*260, home_team_id=1, away_team_id=2,
                              game_date=pd.date_range("2024-01-01", periods=n), home_win=np.arange(n)%2,
                              twelve=np.linspace(.32,.64,n)))
    calls = {i:[[i%4,0,0],[3,1,1]] for i in range(n)}
    boxes = {i:np.array([[.4, i%2, 310],[.6,1,370]]) for i in range(n)}
    q = pd.DataFrame(dict(year=2026, home_team_id=1, away_team_id=2,
                          game_date=pd.date_range("2026-10-01", periods=3)), index=[-1,-2,-3])
    staged = coefficients(pd.concat([frame,q]), boxes, calls)
    p = np.array([.25,.50,.78])
    np.testing.assert_allclose(expit(staged.constant+(1+staged.favorite)*logit(p)),
                               project(frame, boxes, calls, q, p), atol=1e-12)
