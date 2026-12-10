# Simulation

`degradation_injection.py` contains two generations of the model. Every result
in the paper uses the **current** one:

| Class / function | Role |
|---|---|
| `JointTorqueTransmissionAdapter` | virtual motor state + dead zone + spring-damper contact, per joint |
| `attach_transmission_adapter` | hooks the adapter into a robosuite robot's torque output |
| `TransmissionEnvWrapper` | re-attaches the adapter on every `reset()`, logs per-episode diagnostics (CSV, file-locked) and optional per-step traces (`.npz`) |

The legacy `DegradationInjectionWrapper` (action-space perturbation) is kept
for reference only; see paper App. A.

Comments are in Korean; the file is released unmodified from the version that
produced the paper's data.

```bash
pytest tests        # 17 tests: adapter physics, reset semantics, concurrent CSV writes
```

- `gr00t_integration/rollout_policy_patch.py`: the block that goes into
  Isaac-GR00T's `rollout_policy.py`
- `scripts/run_sweep.sh`, `scripts/run_causal_mediation.sh`: data collection

Full walkthrough: [`../docs/reproduce.md`](../docs/reproduce.md).
