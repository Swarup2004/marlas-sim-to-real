"""Score the real flights again from the raw logs and compare with the published table."""
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# flight, value %, mean error cm, closest pair cm
TABLE = [
    ('2026-11-10_190532', 88.6, 2.3, 86),      # map B, live MARLAS
    ('2026-11-10_190720', 82.3, 2.1, 46),      # map B, simple rule
    ('2026-11-10_193216', 91.7, 2.0, 90),      # map A, live MARLAS
    ('2026-11-10_193753', 91.0, 1.7, 45),      # map A, simple rule
    ('2026-11-10_194046', 81.0, 2.2, 90),      # map C, live MARLAS
    ('2026-11-10_195226', 79.6, 2.2, 46),      # map C, simple rule
]


@pytest.mark.parametrize('stamp, value, error, closest', TABLE)
def test_flight_table(stamp, value, error, closest):
    from team_report import score
    before = os.getcwd()
    os.chdir(ROOT)                             # the logs name their plan relative to the repo
    try:
        r = score(stamp)
    finally:
        os.chdir(before)
    assert r['steps'] == '18/18'
    assert abs(r['real_value'] - value) < 0.06
    assert abs(r['err_mean_cm'] - error) < 0.06
    assert abs(r['closest_cm'] - closest) < 0.6
