import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from scripts.nhl_contract_signals import projection, releases


def test_reports_are_delayed_and_cannot_replace_newer_contracts():
    claims = pd.DataFrame(dict(player_id=[8000001]*4, signed_at=["2025-01-01", "2025-01-09",
                          "2023-10-01", "2025-01-12"], published_at=["2025-01-02T10:00Z", "2025-01-07T00:00Z",
                          "2025-01-12T00:00Z", None], aav_usd=[5e6, 7e6, 9e6, 10e6], cap_hit_usd=np.nan,
                          total_usd=np.nan, term_years=3, confidence_tier="A"))
    source = releases(claims)
    assert len(source) == 2
    days = ["2025-01-03", "2025-01-04", "2025-01-10", "2025-01-11", "2025-01-15", "2035-01-15"]
    games = pd.DataFrame(dict(game_date=pd.to_datetime(days)))
    matrix = csr_matrix([[1., -1.]]*6)
    diff, known, coverage = projection(games, matrix, pd.Index([8000001, 8000002]), source)
    np.testing.assert_allclose(diff, [0, 2, 2, 4, 4, 0])
    np.testing.assert_allclose(known, [0, 1, 1, 1, 1, 0])
    np.testing.assert_allclose(coverage, known*.5)
