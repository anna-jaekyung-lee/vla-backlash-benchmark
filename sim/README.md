# Simulation

`degradation_injection.py` contains two generations of the model. The **current** one:

| Class / function | Role |
|---|---|
| `JointTorqueTransmissionAdapter` | virtual motor state + dead zone + spring-damper contact, per joint |
| `attach_transmission_adapter` | hooks the adapter into a robosuite robot's torque output |
| `TransmissionEnvWrapper` | re-attaches the adapter on every `reset()`, logs per-episode diagnostics (CSV, file-locked) and optional per-step traces (`.npz`) |

The legacy `DegradationInjectionWrapper` (action-space perturbation) is kept
for reference only.

Comments are in Korean. v0.1.2 changed `attach_transmission_adapter` to integrate
one physics step per call (it used the 0.05 s control period, 25× too much; see
[`../docs/erratum-2026-12.md`](../docs/erratum-2026-12.md)) and added per-physics-step
reversal/contact counts, the `adapter_time_per_step` self-check and `reset_seed` to the logs.

```bash
pytest tests        # adapter physics, reset semantics, concurrent CSV writes,
                    # physics-rate coupling; the robosuite integration test runs if robosuite 1.4 is installed
python scripts/check_transmission_timing.py   # needs robosuite 1.4: calls and integrated time per env.step()
```

- `gr00t_integration/rollout_policy_patch.py`: the block that goes into
  Isaac-GR00T's `rollout_policy.py`
- `monitor_intervention.py` (v0.3): `MonitoredTransmissionEnvWrapper`, a subclass of
  `TransmissionEnvWrapper` that runs the frozen early-failure monitor at step 200 and applies a
  randomized intervention. `degradation_injection.py` is unchanged.
  `gr00t_integration/rollout_policy_patch_v03.py` is its patch block; without
  `LIBERO_MONITOR_JSON` it builds the v0.2 wrapper. `scripts/setup_v03b.sh` prepares an
  already patched Isaac-GR00T checkout for v0.3b without modifying its `rollout_policy.py`.
  See [`../docs/plan-v0.3.md`](../docs/plan-v0.3.md).
- `compensation.py` (v0.3c): `CompensatedTransmissionAdapter`, a subclass of the adapter that
  adds a gap-closing motor torque; identical to the v0.2 adapter when off.
  `scripts/check_compensation.py` prints the path-error table its default gains were chosen from.
- `scripts/run_sweep.sh`, `scripts/run_causal_mediation.sh`: data collection

Full walkthrough: [`../docs/reproduce.md`](../docs/reproduce.md).

## pi0.5

`pi05_integration/rollout_pi05.py` runs openpi's pi0.5 in the same LIBERO environment and
transmission model as GR00T. `pi05_integration/setup_pi05.sh` installs openpi and the checkpoint next
to an Isaac-GR00T checkout. See [`../docs/plan-v0.4.md`](../docs/plan-v0.4.md).

## v0.5

`compensation_sensing.py` runs the v0.3c compensator with realistic sensing (encoder resolution,
noise, latency, control rate). `scripts/check_compensation_sensing.py` prints the path-error table the
`robust` law was chosen from. `scripts/setup_v05.sh` prepares the cluster checkout;
`pi05_integration/rollout_pi05_v05.py` is the pi0.5 client with the v0.5 factory. See
[`../docs/plan-v0.5.md`](../docs/plan-v0.5.md).

## v0.6

`compensation_motor.py` compensates with no link-side encoder: motor encoder and current only, with
the motor model and b identified beforehand (output locked). `scripts/check_compensation_motor.py`
prints the path-error table the design was chosen from. `scripts/setup_v06.sh` prepares the
cluster checkout; `pi05_integration/rollout_pi05_v06.py` is the pi0.5 client with the v0.6 factory.
See [`../docs/plan-v0.6.md`](../docs/plan-v0.6.md).
