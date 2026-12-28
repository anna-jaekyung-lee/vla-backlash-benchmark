# ---------------------------------------------------------------------------
# v0.3 replacement for rollout_policy_patch.py. Paste this block into Isaac-GR00T's
# gr00t/eval/rollout_policy.py, inside get_libero_env_fn(), right after the LIBERO env object
# `env` is created and before it is returned, in place of the v0.2 block.
#
# monitor_intervention.py and degradation_injection.py (in sim/) must be importable, e.g.
#   export PYTHONPATH=/path/to/vla-backlash-benchmark/sim:$PYTHONPATH
#
# Without LIBERO_MONITOR_JSON this builds exactly the v0.2 TransmissionEnvWrapper, with the
# same environment variables (see rollout_policy_patch.py). With it:
#   LIBERO_MONITOR_JSON          frozen monitor, e.g. models/v03_monitor_scene4.json
#   LIBERO_MONITOR_MODEL         M_G (motion statistics only, default) or M_GS (+ transmission statistics)
#   LIBERO_INTERVENTION          none | scale | smooth            (default none)
#   LIBERO_INTERVENTION_PARAM    scale factor in (0, 1], or smoothing factor in [0, 1)
#   LIBERO_TREAT_PROB            probability an episode is treated (default 0.5)
#   LIBERO_TREAT_SEED            seed for the treatment draws (default 0)
#   LIBERO_DECISION_STEP         control step at which the monitor decides (default 200)
# ---------------------------------------------------------------------------
if os.environ.get("LIBERO_JOINT_TRANSMISSION", "0") == "1":
    from monitor_intervention import wrap_from_env

    env = wrap_from_env(env)
