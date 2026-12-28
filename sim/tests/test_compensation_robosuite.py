"""v0.3c compensation in real robosuite 1.4 (skipped when robosuite is not installed).

Regression guards from sim/scripts/check_compensation.py (5 seeds: at b = 0.3 the mean
end-effector error is 23.9 mm without compensation and 12.8 mm with the default gains; at
b = 1e-4 both are 9.5 mm).
"""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("robosuite")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import check_compensation as cc  # noqa: E402
from compensation import CompensationConfig  # noqa: E402

SEEDS = (0, 1)


@pytest.fixture(scope="module")
def env_and_base():
    env = cc.make_env()
    base = {s: cc.rollout(env, s)[0] for s in SEEDS}
    yield env, base
    env.close()


def test_compensation_halves_path_error_at_large_backlash(env_and_base):
    env, base = env_and_base
    off, _ = cc.mean_error_mm(env, SEEDS, 0.3, CompensationConfig(mode="none"), base)
    on, active = cc.mean_error_mm(env, SEEDS, 0.3, CompensationConfig(), base)
    assert on < 0.7 * off, f"b = 0.3: {on:.1f} mm with compensation vs {off:.1f} mm without"
    assert 0 < active < 1


def test_compensation_leaves_near_zero_backlash_alone(env_and_base):
    env, base = env_and_base
    off, _ = cc.mean_error_mm(env, SEEDS, 1e-4, CompensationConfig(mode="none"), base)
    on, _ = cc.mean_error_mm(env, SEEDS, 1e-4, CompensationConfig(), base)
    assert abs(on - off) < 1.0, f"b = 1e-4: {on:.1f} mm vs {off:.1f} mm"
