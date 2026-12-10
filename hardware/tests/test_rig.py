"""Tests for the rig software, run against the simulated rig (no hardware needed).
    pytest hardware/tests
They check that the encoder protocol round-trips, that the H3 profiles are matched as
pre-registered, and that the analysis recovers known free play from simulated trials."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import profiles
from rig_io import crc8, decode_burst, encode_burst, parse_encoder_line
from analyze_rig import analyze, free_play, h3_metrics, load_trial

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "scripts")


def test_crc_and_burst_roundtrip():
    for raw in (0, 1, 123456, (1 << 21) - 1):
        for status in (0, 0b010, 0b111):
            b = encode_burst(raw, status)
            assert decode_burst(b) == (raw, status, 1)
    bad = bytearray(encode_burst(4242)); bad[3] ^= 0x5A
    assert decode_burst(bytes(bad))[2] == 0
    assert crc8(b"\x00\x00\x00") == 0                     # CRC of zeros with init 0 is 0


def test_parse_encoder_line():
    b = encode_burst(1 << 20, 0b010)                       # half a turn, weak-field bit set
    e = parse_encoder_line(f"{b.hex()} 987654\r\n")
    assert e["enc_raw"] == 1 << 20 and abs(e["enc_deg"] - 180) < 1e-9
    assert e["enc_status"] == 0b010 and e["enc_crc_ok"] == 1 and e["t_pico_us"] == 987654
    with pytest.raises(ValueError):
        parse_encoder_line(">>> ")


def test_h3_profiles_are_matched():
    for speed in (15, 45):
        ps = [profiles.reversal_schedule(K, speed=speed) for K in (4, 16, 48)]
        assert [p.reversals() for p in ps] == [3, 15, 47]
        assert all(abs(p.travel() - 480) < 1e-6 for p in ps)
        assert max(p.duration for p in ps) - min(p.duration for p in ps) < 1e-9
        for p in ps:                                       # starts and ends at rest, starts moving +
            v = np.diff(p.x) / profiles.DT
            assert abs(v[0]) < 1.0 and abs(v[-1]) < 1.0
            assert p.x[np.argmax(np.abs(v) > 1)] < p.x[np.argmax(np.abs(v) > 1) + 10]


def _sim_trial(tmp, gap, profile, seed=1, inertia=8.6e-5, level="L2"):
    cmd = [sys.executable, os.path.join(SCRIPTS, "run_trial.py"), "--sim", "--sim-gap", str(gap),
           "--sim-seed", str(seed), "--sim-inertia", str(inertia), "--servo-id", "1", "--level", level,
           "--session", "S1", "--profile", profile, "--out", str(tmp)]
    subprocess.run(cmd, check=True, capture_output=True)
    js = sorted(tmp.glob("*.json"), key=os.path.getmtime)[-1]
    return load_trial(str(js)[:-5] + ".csv")


@pytest.mark.parametrize("gap", [0.4, 1.15, 2.86, 5.73])
def test_free_play_recovered(tmp_path, gap):
    df, meta = _sim_trial(tmp_path, gap, "char")
    assert meta["simulated"] and meta["n_run_samples"] > 4000
    r = free_play(df)
    assert abs(r["free_play_deg"] - gap) < 0.05             # plateau method
    assert abs(r["lost_motion_deg"] - gap) < 0.2            # cross-check (biased ~+0.1 by its threshold)


def test_h3_lost_motion_matches_gap(tmp_path):
    out = []
    for K in (4, 48):
        df, meta = _sim_trial(tmp_path, 2.86, f"h3:K={K},speed=15")
        out.append(h3_metrics(df, meta))
    assert out[0]["n_reversals"] == 3 and out[1]["n_reversals"] == 47
    assert out[1]["travel_deficit"] > 10 * out[0]["travel_deficit"]
    assert abs(out[1]["lost_motion_per_reversal_deg"] - 2.86) < 0.15


def test_analyze_end_to_end(tmp_path):
    raw = tmp_path / "raw"; raw.mkdir()
    _sim_trial(raw, 2.86, "char")
    _sim_trial(raw, 2.86, "linearity")
    _sim_trial(raw, 2.86, "h3:K=16,speed=15")
    trials = analyze(str(raw), str(tmp_path / "results"))
    assert len(trials) == 3
    assert (tmp_path / "results" / "report.md").exists()
    assert (tmp_path / "results" / "h1_designed_vs_measured.png").exists()
