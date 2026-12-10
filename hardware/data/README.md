# Rig data

- `raw/`: one CSV (every sample) and one JSON (settings, pre-checks, loop timing, git commit) per
  trial, written by `scripts/run_trial.py`. File names:
  `s<servo>_<level>_<load>_<session>_<profile>_r<rep>_<timestamp>.csv`
- `rig_config.json`: home position of each servo, written by `scripts/find_home.py`
- `results/`: written by `analysis/analyze_rig.py` (report.md, summary CSVs, plots)
- `sim_dryrun/`: simulated runs (`--sim`); ignored by git and never analyzed with real data

CSV columns: `phase` (pre = seating move, run = profile), `t` (s), `goal_deg`, `servo_deg`
(relative to home), `servo_counts`, `servo_vel_rpm`, `servo_current_mA`, `enc_raw` (21-bit),
`enc_deg`, `enc_status` (bit 0 over-speed, bit 1 weak field, bit 2 under-voltage), `enc_crc_ok`,
`t_pico_us`, `dt_servo_ms` / `dt_enc_ms` (read times).
