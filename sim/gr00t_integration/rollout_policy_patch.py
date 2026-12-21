# ---------------------------------------------------------------------------
# Paste this block into Isaac-GR00T's gr00t/eval/rollout_policy.py, inside
# get_libero_env_fn(), right after the LIBERO env object `env` is created and
# before it is returned. It is a no-op unless LIBERO_JOINT_TRANSMISSION=1.
#
# degradation_injection.py (in sim/) must be importable, e.g.
#   export PYTHONPATH=/path/to/vla-backlash-benchmark/sim:$PYTHONPATH
#
# Environment variables
#   LIBERO_JOINT_TRANSMISSION      "1" to enable the transmission model
#   LIBERO_BACKLASH_RAD            imposed backlash b in rad = total free-play width (contact at |delta| > b/2)
#                                  use a tiny b (e.g. 1e-4) for the 'model on, ~zero backlash' control;
#                                  b = 0 bypasses the model entirely
#   LIBERO_DIAGNOSTIC_LOG          per-episode diagnostics CSV (appended, flock-safe)
#   LIBERO_EXTRA_LOG_N_ACTION_STEPS  copied into every CSV row (causal-mediation runs)
#   LIBERO_TRAJECTORY_SAVE_DIR     optional: save per-step torque traces as .npz
#   LIBERO_TRAJECTORY_SAVE_PREFIX  filename prefix for those .npz files
# ---------------------------------------------------------------------------
if os.environ.get("LIBERO_JOINT_TRANSMISSION", "0") == "1":
    from degradation_injection import TransmissionEnvWrapper

    backlash_rad = float(os.environ.get("LIBERO_BACKLASH_RAD", "0.0"))
    diag_log = os.environ.get("LIBERO_DIAGNOSTIC_LOG", None)
    extra_fields = {}
    nas_env = os.environ.get("LIBERO_EXTRA_LOG_N_ACTION_STEPS", None)
    if nas_env is not None:
        extra_fields["n_action_steps"] = int(nas_env)
    traj_dir = os.environ.get("LIBERO_TRAJECTORY_SAVE_DIR", None)
    traj_prefix = os.environ.get("LIBERO_TRAJECTORY_SAVE_PREFIX", "episode")

    # The wrapper re-attaches the transmission adapter on every reset():
    # robosuite builds a new Robot object per reset, so attaching once at
    # construction time silently stops working after the first episode.
    env = TransmissionEnvWrapper(
        env,
        backlash_rad_fn=lambda: backlash_rad,
        diagnostic_log_path=diag_log,
        extra_log_fields=extra_fields,
        trajectory_save_dir=traj_dir,
        trajectory_save_prefix=traj_prefix,
    )
