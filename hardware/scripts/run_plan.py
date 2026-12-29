"""Run a pre-registered block of trials (see hardware/protocols.md). Re-running the same command
skips trials that are already in the data folder, so an interrupted block can be resumed.

H1 (one assembly session of one servo: encoder linearity, then free play at every level):
  python run_plan.py h1 --servo-id 1 --session S1 --servo-port /dev/ttyUSB0 --encoder-port /dev/ttyACM0
H3 (one servo, level L2, 8 nuts: 3 schedules x 2 speeds x 5 repetitions, randomized order):
  python run_plan.py h3 --servo-id 1 --session S1 --servo-port /dev/ttyUSB0 --encoder-port /dev/ttyACM0
H2a (hardware/protocol-h2.md; one servo, session S3, 500 Hz, level order and trials within a level
randomized, the free-play `char` first at each level):
  python run_plan.py h2 --servo-id 1 --session S3 --servo-port /dev/ttyUSB0 --encoder-port /dev/ttyACM0
Dry run of either without hardware:
  python run_plan.py h1 --servo-id 1 --session S1 --sim
"""
import argparse
import glob
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_REAL = os.path.join(HERE, "..", "data", "raw")
DATA_SIM = os.path.join(HERE, "..", "data", "sim_dryrun")     # dry runs never mix with real data
SEED_BASE = 20261210                     # pre-registered: order seed = SEED_BASE + 100*servo + block
LEVELS = ["L0", "L1", "L2", "L3"]
SIM_GAPS = {"L0": 0.4, "L1": 1.15, "L2": 2.86, "L3": 5.73}


def data_dir(sim):
    return DATA_SIM if sim else DATA_REAL


def trial_exists(servo_id, level, load, session, prof_tag, rep, sim):
    pat = f"s{servo_id}_{level}_{load}_{session}_{prof_tag}_r{rep}_*" + ("_SIM" if sim else "") + ".json"
    hits = glob.glob(os.path.join(data_dir(sim), pat))
    return [h for h in hits if sim or not h.endswith("_SIM.json")]


def run_trial(a, level, load, profile, rep, rate=None):
    cmd = [sys.executable, os.path.join(HERE, "run_trial.py"), "--servo-id", str(a.servo_id), "--level", level,
           "--load", load, "--session", a.session, "--profile", profile, "--rep", str(rep), "--out", data_dir(a.sim)]
    if rate is not None:
        cmd += ["--rate", str(rate)]
    if a.sim:
        cmd += ["--sim", "--sim-gap", str(SIM_GAPS[level]), "--sim-seed", str(rep)]
    else:
        cmd += ["--servo-port", a.servo_port, "--encoder-port", a.encoder_port, "--baud", str(a.baud)]
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit(f"trial failed ({profile}, {level}, rep {rep}); fix the problem and re-run to resume")


def ask(msg, a):
    if a.sim or a.yes:
        print(f"[{msg}]")
    else:
        input(f"\n>>> {msg}  Press Enter when done. ")


def plan_h1(a):
    rng = random.Random(SEED_BASE + 100 * a.servo_id + int(a.session.lstrip("S") or 0))
    order = LEVELS[:]
    rng.shuffle(order)
    print(f"H1 servo {a.servo_id} session {a.session}: linearity at L2, then free play at {order}")
    if not trial_exists(a.servo_id, "L2", "nuts8", a.session, "linearity", 1, a.sim):
        ask("Set the rotor to level L2 (3 dots at the home mark), deck on.", a)
        run_trial(a, "L2", "nuts8", "linearity", 1)
    current = "L2"
    for lv in order:
        if trial_exists(a.servo_id, lv, "nuts8", a.session, "char", 1, a.sim):
            print(f"skip {lv}: already recorded")
            continue
        if lv != current:
            ask(f"Lift the deck and rotor, set level {lv} ({LEVELS.index(lv) + 1} dot(s) at the home mark), "
                "put rotor and deck back.", a)
            current = lv
        run_trial(a, lv, "nuts8", "char", 1)


def plan_h3(a):
    trials = [(K, v, rep) for K in (4, 16, 48) for v in (15, 45) for rep in range(1, 6)]
    random.Random(SEED_BASE + 100 * a.servo_id + 3).shuffle(trials)
    print(f"H3 servo {a.servo_id} session {a.session}: {len(trials)} trials at L2 with 8 nuts, randomized order")
    ask("Rotor at level L2 with all 8 nuts in the disk, deck on.", a)
    for i, (K, v, rep) in enumerate(trials, 1):
        tag = f"h3_K{K}_v{v}"
        if trial_exists(a.servo_id, "L2", "nuts8", a.session, tag, rep, a.sim):
            continue
        print(f"--- {i}/{len(trials)}: K={K}, {v} deg/s, rep {rep}")
        run_trial(a, "L2", "nuts8", f"h3:K={K},speed={v}", rep)


H2_SEED = 20261229                      # hardware/protocol-h2.md: order seed = H2_SEED + 100*servo
H2_RATE = 500
REPLAYS = sorted(glob.glob(os.path.join(HERE, "..", "profiles", "replay", "*.csv")))


def plan_h2_trials(servo_id):
    """[(level, profile spec, tag, rep)] in run order."""
    rng = random.Random(H2_SEED + 100 * servo_id)
    order = LEVELS[:]
    rng.shuffle(order)
    trials = []
    for lv in order:
        block = [("chirp", "chirp", r) for r in (1, 2)] + [("char:amp=25,speed=45,cycles=5", "char_a25_v45_c5", r) for r in (1, 2)]
        if lv != "L0":
            block += [(f"replay:file={p}", "replay-" + os.path.basename(p)[:-4], 1) for p in REPLAYS]
        rng.shuffle(block)
        trials += [(lv, "char", "char", 1)] + [(lv,) + x for x in block]
    return trials


def plan_h2(a):
    if len(REPLAYS) != 6:
        sys.exit(f"expected the 6 replay profiles in hardware/profiles/replay, found {len(REPLAYS)}")
    trials = plan_h2_trials(a.servo_id)
    levels = list(dict.fromkeys(lv for lv, *_ in trials))
    print(f"H2a servo {a.servo_id} session {a.session}: {len(trials)} trials at {H2_RATE} Hz, levels in order {levels}")
    current = None
    for i, (lv, spec, tag, rep) in enumerate(trials, 1):
        if trial_exists(a.servo_id, lv, "nuts8", a.session, tag, rep, a.sim):
            continue
        if lv != current:
            ask(f"Lift the deck and rotor, set level {lv} ({LEVELS.index(lv) + 1} dot(s) at the home mark), "
                "8 nuts in the disk, put rotor and deck back.", a)
            current = lv
        print(f"--- {i}/{len(trials)}: {lv} {tag} rep {rep}")
        run_trial(a, lv, "nuts8", spec, rep, rate=H2_RATE)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", choices=["h1", "h3", "h2"])
    ap.add_argument("--servo-id", type=int, required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--servo-port"); ap.add_argument("--encoder-port")
    ap.add_argument("--baud", type=int, default=1_000_000)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--yes", action="store_true", help="do not pause for manual steps")
    a = ap.parse_args()
    if not a.sim and not (a.servo_port and a.encoder_port):
        sys.exit("give --servo-port and --encoder-port (or --sim)")
    {"h1": plan_h1, "h3": plan_h3, "h2": plan_h2}[a.plan](a)
    print("block complete. Analyze with:  python ../analysis/analyze_rig.py" + (" ../data/sim_dryrun ../data/sim_dryrun/results" if a.sim else ""))


if __name__ == "__main__":
    main()
