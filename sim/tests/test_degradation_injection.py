"""
degradation_injection.py 회귀 테스트 4종.

pytest 있으면 `pytest test_degradation_injection.py -v`로, 없으면
`python3 test_degradation_injection.py`로도 그냥 실행 가능(맨 아래 __main__).

지금까지 두 번(dict-slicing, velocity 인과관계) 버그가 "새 기능 추가 시
기존 가정이 조용히 깨지는" 패턴으로 났었기 때문에, 이 4개를 코드 건드릴
때마다 자동으로 돌려서 같은 패턴의 회귀를 예방한다.
"""
import numpy as np
from degradation_injection import (
    DegradationInjectionWrapper,
    WearModel,
    WearModelConfig,
    ThermalModel,
    ThermalModelConfig,
    JointTorqueTransmissionAdapter,
    TransmissionAdapterConfig,
    TransmissionEnvWrapper,
    ContactState,
)


class _ArrayEnv:
    def reset(self, **kwargs):
        return np.zeros(4), {}

    def step(self, action):
        return np.zeros(4), 0.0, False, False, {}


class _DictEnv:
    def reset(self, **kwargs):
        return {}, {}

    def step(self, action):
        return {}, 0.0, False, False, {}


def test_baseline_exact_passthrough():
    """initial_backlash_deg=0, k_wear=0, heating=0 이면 action이 완전히 그대로(bit-exact) 나가야 함.
    (리뷰: initial_backlash_deg 기본값이 0.05라서 "k_wear=0이면 pass-through"라는 암묵적 가정이
    깨졌던 지점 — 이제 둘 다 명시적으로 0을 줘야 한다는 걸 테스트로 고정."""
    env = _ArrayEnv()
    w = WearModel(WearModelConfig(initial_backlash_deg=0.0, k_wear=0.0))
    t = ThermalModel(ThermalModelConfig(heating_rate_c_per_step=0.0))
    wrapped = DegradationInjectionWrapper(env, w, t)
    wrapped.reset()

    original = np.array([0.37, -0.82, 0.05, -0.99], dtype=np.float32)
    for _ in range(30):  # 여러 스텝 반복해도 계속 무변화여야 함
        obs, reward, terminated, truncated, info = wrapped.step(original.copy())
        assert info["backlash_deg"] == 0.0, f"backlash가 0이어야 하는데 {info['backlash_deg']}"

    # 마지막 스텝 결과가 원본이랑 bit-exact 확인은 wrapper 내부 상태가 아니라
    # env.step에 실제로 전달된 action으로 해야 하므로, env를 살짝 바꿔서 캡처.
    captured = {}

    class _CapturingEnv(_ArrayEnv):
        def step(self, action):
            captured["action"] = action.copy()
            return super().step(action)

    wrapped2 = DegradationInjectionWrapper(
        _CapturingEnv(),
        WearModel(WearModelConfig(initial_backlash_deg=0.0, k_wear=0.0)),
        ThermalModel(ThermalModelConfig(heating_rate_c_per_step=0.0)),
    )
    wrapped2.reset()
    wrapped2.step(original.copy())
    assert np.array_equal(captured["action"], original), "베이스라인인데 action이 변형됨"
    assert captured["action"].dtype == np.float32, "dtype이 변형됨"
    print("OK: test_baseline_exact_passthrough")


def test_dead_zone_stops_wear():
    """backlash가 이미 큰 상태에서 그 폭보다 훨씬 작은 진동만 주면(dead zone 안에 갇힘),
    follower가 실제로 안 움직이므로 마모가 더 이상 안 쌓여야 함 (velocity 인과관계 수정 검증)."""
    env = _ArrayEnv()
    w = WearModel(WearModelConfig(initial_backlash_deg=0.5, k_wear=0.05))
    t = ThermalModel(ThermalModelConfig(heating_rate_c_per_step=0.0))
    wrapped = DegradationInjectionWrapper(env, w, t)
    wrapped.reset()

    wrapped.step(np.array([0.5], dtype=np.float32))  # dead zone 채우는 첫 스텝
    after_first = w.get_backlash_rad().copy()

    for _ in range(15):
        wrapped.step(np.array([0.5001], dtype=np.float32))  # dead zone 폭보다 훨씬 작은 진동
    after_trapped = w.get_backlash_rad().copy()

    assert np.allclose(after_first, after_trapped, atol=1e-9), (
        f"dead zone에 갇혔는데 backlash가 늘어남: {after_first} -> {after_trapped}"
    )
    print("OK: test_dead_zone_stops_wear")


def test_dict_array_parity():
    """같은 논리적 action을 배열로 줬을 때와 {'a': 배열} 형태의 dict로 줬을 때,
    동일한 wear/thermal 설정이면 결과(왜곡된 action, 누적 backlash)가 일치해야 함."""
    seq = [
        np.array([0.3, -0.5, 0.7], dtype=np.float32),
        np.array([0.35, -0.4, 0.6], dtype=np.float32),
        np.array([-0.2, 0.1, 0.9], dtype=np.float32),
        np.array([-0.25, 0.6, -0.3], dtype=np.float32),
    ]

    w_arr = WearModel(WearModelConfig(initial_backlash_deg=0.0, k_wear=0.03))
    t_arr = ThermalModel(ThermalModelConfig(heating_rate_c_per_step=0.02))
    wrapped_arr = DegradationInjectionWrapper(_ArrayEnv(), w_arr, t_arr)
    wrapped_arr.reset()
    for a in seq:
        wrapped_arr.step(a.copy())

    w_dict = WearModel(WearModelConfig(initial_backlash_deg=0.0, k_wear=0.03))
    t_dict = ThermalModel(ThermalModelConfig(heating_rate_c_per_step=0.02))
    wrapped_dict = DegradationInjectionWrapper(_DictEnv(), w_dict, t_dict)
    wrapped_dict.reset()
    for a in seq:
        wrapped_dict.step({"a": a.copy()})

    assert np.allclose(w_arr.get_backlash_rad(), w_dict.get_backlash_rad(), atol=1e-9), (
        f"array vs dict 경로의 backlash가 다름: {w_arr.get_backlash_rad()} vs {w_dict.get_backlash_rad()}"
    )
    assert np.allclose(t_arr.get_temp_c_array(), t_dict.get_temp_c_array(), atol=1e-9), (
        f"array vs dict 경로의 temp가 다름: {t_arr.get_temp_c_array()} vs {t_dict.get_temp_c_array()}"
    )
    print("OK: test_dict_array_parity")


def test_session_boundary_cooling():
    """episodes_per_session=3이면, 에피소드 1->2->3 사이엔 온도가 안 식고(누적),
    3->4 경계에서만 ambient로 리셋되어야 함."""
    env = _ArrayEnv()
    w = WearModel(WearModelConfig(initial_backlash_deg=0.0, k_wear=0.0))
    t = ThermalModel(ThermalModelConfig(heating_rate_c_per_step=0.3, ambient_temp_c=25.0))
    wrapped = DegradationInjectionWrapper(env, w, t, episodes_per_session=3)

    temps_at_episode_start = []
    for ep in range(4):
        wrapped.reset()
        temps_at_episode_start.append(t.temp_c)
        for _ in range(5):
            wrapped.step(np.array([0.9, 0.9, 0.9, 0.9], dtype=np.float32))

    # 에피소드 0 시작(첫 세션 시작)은 ambient(25.0)여야 함
    assert abs(temps_at_episode_start[0] - 25.0) < 1e-6, temps_at_episode_start
    # 에피소드 1, 2 시작은 세션 안이라 25.0보다 높아야 함(안 식었으므로)
    assert temps_at_episode_start[1] > 25.0, temps_at_episode_start
    assert temps_at_episode_start[2] > 25.0, temps_at_episode_start
    # 에피소드 3 시작은 새 세션(3의 배수 인덱스) 경계라 다시 25.0으로 리셋됐어야 함
    assert abs(temps_at_episode_start[3] - 25.0) < 1e-6, temps_at_episode_start
    print("OK: test_session_boundary_cooling")


def test_wear_resets_with_thermal_at_session_boundary():
    """2026-08-04 발견된 버그의 회귀 테스트: episodes_per_session=1(기본값, '정적 스윕' 모드)이면
    마모도 thermal처럼 에피소드마다 초기값으로 리셋되어야 함. 예전엔 thermal만 리셋되고
    wear는 절대 안 리셋돼서, n_episodes가 클수록 뒷쪽 에피소드가 조용히 더 심하게
    열화된 상태로 도는 숨은 편향이 있었음(50 episode sweep에서 발견)."""
    env = _ArrayEnv()
    w = WearModel(WearModelConfig(initial_backlash_deg=0.0, k_wear=0.05))
    t = ThermalModel(ThermalModelConfig(heating_rate_c_per_step=0.0))
    wrapped = DegradationInjectionWrapper(env, w, t, episodes_per_session=1)

    backlash_at_episode_start = []
    for ep in range(3):
        wrapped.reset()
        backlash_at_episode_start.append(np.max(w.get_backlash_rad()) if not np.isscalar(w.get_backlash_rad()) else w.get_backlash_rad())
        for _ in range(10):
            a = np.array([0.9, -0.9, 0.9, -0.9], dtype=np.float32)  # 매 스텝 방향 반전 -> velocity 계속 발생 -> 마모 누적
            wrapped.step(a)

    # 매 에피소드 시작 시점의 backlash가 전부 초기값(0.0)이어야 함 -- 안 그러면 누적되고 있는 것
    for i, b in enumerate(backlash_at_episode_start):
        assert abs(b - 0.0) < 1e-9, (
            f"episode {i} 시작 시점 backlash가 {b}로 0이 아님 -- "
            f"episodes_per_session=1인데도 마모가 리셋 안 되고 누적되는 버그"
        )
    print("OK: test_wear_resets_with_thermal_at_session_boundary")

def test_transmission_zero_torque_no_drift():
    """리뷰 지적 #2 반영: tau=0이고 link이 고정돼 있으면(gravity/부하 없음),
    motor state가 임의로 표류하면 안 됨 -- 예전 버전은 상수 torque에서
    영원히 종단속도로 회전했는데, 이번엔 tau=0이면 motor도 정지 상태를
    유지해야 함."""
    adapter = JointTorqueTransmissionAdapter(n_joints=1)
    adapter.reset(link_pos=np.array([0.3]))  # 실제 초기 관절각(0이 아닌 값)으로 초기화
    link_pos = np.array([0.3])
    link_vel = np.array([0.0])
    for _ in range(500):
        tau, diag = adapter.step(
            commanded_motor_torque=np.array([0.0]),
            link_pos=link_pos, link_vel=link_vel,
            backlash_rad=0.1, dt=0.002,
        )
    assert abs(diag["motor_pos"][0] - 0.3) < 1e-3, (
        f"tau=0인데 motor가 표류함: motor_pos={diag['motor_pos'][0]}, 시작값=0.3"
    )
    print("OK: test_transmission_zero_torque_no_drift")


def test_transmission_actual_link_coupling():
    """리뷰 지적 #1 반영(가장 핵심): 같은 명령 torque라도 link를 고정한 경우와
    자유롭게(고정된 값이 아니라 계속 움직이게) 둔 경우 결과(접촉력, motor 상태)가
    달라져야 함 -- 이게 진짜 "실제 link state와 결합됐는지"의 증거."""
    dt = 0.002
    backlash = 0.1
    tau_cmd = np.array([1.0])

    # 케이스 A: link이 고정(안 움직임)
    adapter_a = JointTorqueTransmissionAdapter(n_joints=1)
    adapter_a.reset(link_pos=np.array([0.0]))
    for _ in range(300):
        tau_a, diag_a = adapter_a.step(tau_cmd, np.array([0.0]), np.array([0.0]), backlash, dt)

    # 케이스 B: link이 motor를 어느 정도 따라 움직임(간단히 motor_pos의 80%를 link도 따라가게)
    adapter_b = JointTorqueTransmissionAdapter(n_joints=1)
    adapter_b.reset(link_pos=np.array([0.0]))
    link_pos_b = np.array([0.0])
    for _ in range(300):
        tau_b, diag_b = adapter_b.step(tau_cmd, link_pos_b, np.array([0.0]), backlash, dt)
        link_pos_b = link_pos_b + 0.8 * (diag_b["motor_pos"] - link_pos_b) * 0.05  # 느슨하게 따라감

    # 두 케이스의 relative_displacement(혹은 motor_pos)가 명확히 달라야 함 -- 같으면
    # link 상태가 결과에 전혀 영향을 안 준다는 뜻(=예전 open-loop 버그 재발)
    assert abs(diag_a["motor_pos"][0] - diag_b["motor_pos"][0]) > 1e-3, (
        "link을 고정 vs 움직이게 했는데 motor_pos가 동일함 -- link state가 실제로 "
        "반영 안 되고 있음(open-loop 회귀)"
    )
    print(f"OK: test_transmission_actual_link_coupling (고정: {diag_a['motor_pos'][0]:.4f}, "
          f"결합: {diag_b['motor_pos'][0]:.4f})")


def test_transmission_stationary_contact_persistence():
    """리뷰 지적 #3 반영: positive flank에 접촉한 채로 정지해도(motor_vel=0 근처)
    접촉 상태가 FREE로 잘못 풀리면 안 됨 -- 접촉 유지 중엔 계속 POSITIVE_CONTACT."""
    from degradation_injection import ContactState
    adapter = JointTorqueTransmissionAdapter(n_joints=1)
    adapter.reset(link_pos=np.array([0.0]))
    link_pos = np.array([0.0])
    dt = 0.002
    backlash = 0.1
    # 충분히 밀어서 positive flank에 접촉시킴
    for _ in range(300):
        tau, diag = adapter.step(np.array([1.0]), link_pos, np.array([0.0]), backlash, dt)
    assert diag["contact_state"][0] == ContactState.POSITIVE_CONTACT, "접촉이 안 됨(사전조건 실패)"
    # 이제 정지시키기 위해 작은 유지 토크만 계속 줌(관성으로 인한 표류 최소화) --
    # 유지 토크는 contact_stiffness 스케일 대비 반발력을 이길 수 있을 만큼은 되어야 함
    for _ in range(100):
        tau, diag = adapter.step(np.array([2.0]), link_pos, np.array([0.0]), backlash, dt)
    assert diag["contact_state"][0] == ContactState.POSITIVE_CONTACT, (
        f"접촉 유지 중(정지 근처)인데 상태가 풀림: {diag['contact_state'][0]}"
    )
    print("OK: test_transmission_stationary_contact_persistence")


def test_transmission_backlash_width_scaling():
    """리뷰 지적 #4 반영: backlash 폭을 2배로 하면, 방향반전 후 gap을 건너는 데
    필요한 motor 이동량(=gap traversal angle)도 대략 2배가 되어야 함."""
    dt = 0.002
    tau_cmd_fwd = np.array([1.0])
    tau_cmd_rev = np.array([-1.0])

    def gap_traversal_angle(backlash):
        adapter = JointTorqueTransmissionAdapter(n_joints=1)
        adapter.reset(link_pos=np.array([0.0]))
        link_pos = np.array([0.0])
        for _ in range(300):
            tau, diag = adapter.step(tau_cmd_fwd, link_pos, np.array([0.0]), backlash, dt)
        motor_at_reversal = diag["motor_pos"][0]
        # 반전 후 다시 접촉(POSITIVE->NEGATIVE)까지 motor가 이동한 거리
        for _ in range(2000):
            tau, diag = adapter.step(tau_cmd_rev, link_pos, np.array([0.0]), backlash, dt)
            from degradation_injection import ContactState
            if diag["contact_state"][0] == ContactState.NEGATIVE_CONTACT:
                return abs(motor_at_reversal - diag["motor_pos"][0])
        return None

    d1 = gap_traversal_angle(0.1)
    d2 = gap_traversal_angle(0.2)
    assert d1 is not None and d2 is not None, "반전 후 반대쪽 접촉까지 도달 못함(타임아웃)"
    ratio = d2 / d1
    assert 1.5 < ratio < 2.5, f"backlash 2배인데 gap traversal 비율이 2배 근처가 아님: {ratio:.2f}"
    print(f"OK: test_transmission_backlash_width_scaling (비율={ratio:.2f})")


def test_transmission_sign_symmetry():
    """리뷰 지적 #6 반영: +tau->-tau 반전과 -tau->+tau 반전이 대칭적으로 동작해야 함."""
    dt = 0.002
    backlash = 0.1

    def run(sign):
        adapter = JointTorqueTransmissionAdapter(n_joints=1)
        adapter.reset(link_pos=np.array([0.0]))
        link_pos = np.array([0.0])
        for _ in range(300):
            adapter.step(np.array([sign * 1.0]), link_pos, np.array([0.0]), backlash, dt)
        for _ in range(300):
            tau, diag = adapter.step(np.array([-sign * 1.0]), link_pos, np.array([0.0]), backlash, dt)
        return abs(diag["motor_pos"][0])

    pos_then_neg = run(1.0)
    neg_then_pos = run(-1.0)
    assert abs(pos_then_neg - neg_then_pos) < 1e-2, (
        f"+->- 와 -->+ 반전이 비대칭: {pos_then_neg:.4f} vs {neg_then_pos:.4f}"
    )
    print(f"OK: test_transmission_sign_symmetry ({pos_then_neg:.4f} ≈ {neg_then_pos:.4f})")


def test_transmission_timestep_invariance():
    """리뷰 지적 #timestep 반영: dt를 절반으로 줄이고 n_substeps을 2배로 해서
    (=총 물리시간 동일) 최종 motor_pos가 크게 안 달라져야 함(수치안정성/일관성)."""
    backlash = 0.1
    link_pos = np.array([0.0])

    adapter1 = JointTorqueTransmissionAdapter(n_joints=1)
    adapter1.reset(link_pos=link_pos)
    for _ in range(150):
        tau, diag1 = adapter1.step(np.array([1.0]), link_pos, np.array([0.0]), backlash, dt=0.004, n_substeps=1)

    adapter2 = JointTorqueTransmissionAdapter(n_joints=1)
    adapter2.reset(link_pos=link_pos)
    for _ in range(150):
        tau, diag2 = adapter2.step(np.array([1.0]), link_pos, np.array([0.0]), backlash, dt=0.004, n_substeps=4)

    rel_err = abs(diag1["motor_pos"][0] - diag2["motor_pos"][0]) / max(abs(diag2["motor_pos"][0]), 1e-6)
    assert rel_err < 0.1, f"substep 1 vs 4에서 motor_pos가 10% 넘게 다름: {rel_err:.3f}"
    print(f"OK: test_transmission_timestep_invariance (상대오차={rel_err:.4f})")


def test_transmission_multi_joint_independence():
    """리뷰 지적 #9 반영: joint 1의 방향반전이 joint 0의 접촉상태에 영향을 주면 안 됨."""
    from degradation_injection import ContactState
    adapter = JointTorqueTransmissionAdapter(n_joints=2)
    link_pos = np.array([0.0, 0.0])
    adapter.reset(link_pos=link_pos)
    # joint 0은 계속 +방향, joint 1은 반전시킴
    for _ in range(300):
        tau, diag = adapter.step(np.array([1.0, 1.0]), link_pos, np.array([0.0, 0.0]), 0.1, 0.002)
    state0_before = diag["contact_state"][0]
    for _ in range(300):
        tau, diag = adapter.step(np.array([1.0, -1.0]), link_pos, np.array([0.0, 0.0]), 0.1, 0.002)
    assert diag["contact_state"][0] == state0_before == ContactState.POSITIVE_CONTACT, (
        f"joint1 반전이 joint0 상태에 영향을 줌: joint0 상태 {state0_before} -> {diag['contact_state'][0]}"
    )
    print("OK: test_transmission_multi_joint_independence")


def test_transmission_gap_no_load_transfer():
    """gap(FREE) 안에서는 접촉력이 정확히 0이어야 함(에너지 생성/부하 유출 없음) --
    리뷰 지적 #8(energy sanity)의 최소 버전."""
    adapter = JointTorqueTransmissionAdapter(n_joints=1)
    adapter.reset(link_pos=np.array([0.0]))
    # motor_pos가 아직 backlash half-width 안쪽에 있는 첫 스텝들에서는 tau_transmitted가 0이어야 함
    tau, diag = adapter.step(np.array([0.5]), np.array([0.0]), np.array([0.0]), backlash_rad=0.1, dt=0.002)
    assert abs(tau[0]) < 1e-6, f"gap(FREE) 안인데 transmitted torque가 0이 아님: {tau[0]}"
    print("OK: test_transmission_gap_no_load_transfer")


def test_wrapper_passthrough_mode_does_not_alter_action():
    """action_space_degradation_enabled=False면, 이 wrapper는 action을 전혀 안
    건드리고 env.step()에 원본 그대로 넘겨야 함 -- 새 joint-torque transmission
    방식을 쓸 때 이중 적용을 막기 위한 핵심 전제조건."""
    class _RecordingEnv:
        def __init__(self):
            self.received_actions = []
        def reset(self, **kwargs):
            return np.zeros(4), {}
        def step(self, action):
            self.received_actions.append(np.array(action, copy=True))
            return np.zeros(4), 0.0, False, False, {"success": False}

    env = _RecordingEnv()
    w = WearModel(WearModelConfig(initial_backlash_deg=5.0, k_wear=10.0))  # 일부러 큰 마모값
    t = ThermalModel(ThermalModelConfig(heating_rate_c_per_step=5.0))     # 일부러 큰 발열값
    wrapped = DegradationInjectionWrapper(env, w, t, action_space_degradation_enabled=False)
    wrapped.reset()

    sent_actions = [np.array([0.9, -0.9, 0.5, -0.5], dtype=np.float32) for _ in range(10)]
    for a in sent_actions:
        wrapped.step(a)

    assert len(env.received_actions) == len(sent_actions)
    for sent, received in zip(sent_actions, env.received_actions):
        assert np.allclose(sent, received), (
            f"pass-through 모드인데 action이 변형됨: 원본={sent}, 실제전달={received}"
        )
    print("OK: test_wrapper_passthrough_mode_does_not_alter_action")


def test_transmission_wrapper_captures_true_success_flag():
    """리뷰 지적(outcome leakage) 반영: n_steps<720 같은 proxy가 아니라 env가
    실제로 보고하는 info['success']를 정확히 캡처해야 함."""
    class _FakeRobot:
        _last_transmission_diagnostics = None
    class _FakeInnerEnv:
        def __init__(self):
            self.robots = [_FakeRobot()]
        def reset(self, **kwargs):
            return np.zeros(4), {}
        def step(self, action):
            return np.zeros(4), 1.0, True, False, {"success": True}
        @property
        def unwrapped(self):
            return self
        @property
        def _env(self):
            return self

    fw = TransmissionEnvWrapper.__new__(TransmissionEnvWrapper)
    fw.diagnostic_log_path = None
    fw._episode_diag_buffer = []
    fw._prev_contact_state = None
    fw._episode_true_success = None
    fw._episode_terminated_naturally = False
    fw.env = _FakeInnerEnv()
    fw._attach_to_current_robot = lambda: None

    fw.reset()
    fw.step(np.zeros(4))
    assert fw._episode_true_success is True, "info['success']를 정확히 캡처 못함"
    assert fw._episode_terminated_naturally is True, "terminated flag를 정확히 캡처 못함"
    print("OK: test_transmission_wrapper_captures_true_success_flag")


def test_transmission_wrapper_saves_trajectory_npz():
    """Priority 4(하드웨어 replay 검증)용: trajectory_save_dir가 설정되면 에피소드 원본
    시계열이 npz로 저장되어야 함 -- diagnostic_log_path 없이도 독립적으로 동작해야 함."""
    import tempfile
    class _FakeRobot:
        def __init__(self):
            self._last_transmission_diagnostics = {
                "transmitted_torque": np.array([1.0, 0.5]),
                "link_pos": np.array([0.1, 0.2]),
                "relative_displacement": np.array([0.01, 0.02]),
                "contact_state": np.array([ContactState.POSITIVE_CONTACT, ContactState.FREE], dtype=np.int8),
            }
    class _FakeInnerEnv:
        def __init__(self):
            self.robots = [_FakeRobot()]
        def reset(self, **kwargs):
            return np.zeros(4), {}
        def step(self, action):
            return np.zeros(4), 1.0, True, False, {"success": True}
        @property
        def unwrapped(self):
            return self
        @property
        def _env(self):
            return self

    with tempfile.TemporaryDirectory() as tmpdir:
        fw = TransmissionEnvWrapper.__new__(TransmissionEnvWrapper)
        fw.diagnostic_log_path = None  # CSV 로깅 없이 궤적 저장만
        fw.trajectory_save_dir = tmpdir
        fw.trajectory_save_prefix = "test"
        fw._episode_counter = 0
        fw._episode_diag_buffer = []
        fw._prev_contact_state = None
        fw._episode_true_success = None
        fw._episode_terminated_naturally = False
        fw.backlash_rad_fn = lambda: 0.05
        fw.extra_log_fields = {}
        fw._instance_uid = "testuid"
        fw.env = _FakeInnerEnv()
        fw._attach_to_current_robot = lambda: None

        fw.reset()
        for _ in range(5):
            fw.step(np.zeros(4))
        fw.reset()  # flush

        import os
        files = os.listdir(tmpdir)
        assert len(files) == 1, f"npz 파일이 정확히 1개 저장되어야 함: {files}"
        data = np.load(os.path.join(tmpdir, files[0]))
        assert data["transmitted_torque"].shape == (5, 2), "저장된 torque shape이 (T, n_joints)와 안 맞음"
        assert bool(data["true_success"]) is True, "true_success가 정확히 저장 안 됨"
    print("OK: test_transmission_wrapper_saves_trajectory_npz")


def test_concurrent_csv_writes_do_not_corrupt_header():
    """리뷰 지적 반영(2026-08-13 발견 버그) -- n_envs>1 병렬 실행 시 여러 프로세스가
    동시에 CSV에 쓸 때, 헤더가 중복되거나 데이터 행 중간에 헤더가 끼어들면 안 됨.
    실제 멀티프로세스로 여러 wrapper 인스턴스가 동시에 같은 파일에 flush하는 상황을
    시뮬레이션(스레드로 근사 -- GIL 때문에 완벽한 재현은 아니지만 flock 로직 자체는
    검증됨)."""
    import tempfile
    import threading
    import csv as csv_module

    class _FakeRobot:
        def __init__(self):
            self._last_transmission_diagnostics = {
                "transmitted_torque": np.array([1.0]),
                "link_pos": np.array([0.1]),
                "relative_displacement": np.array([0.01]),
                "contact_state": np.array([ContactState.FREE], dtype=np.int8),
            }
    class _FakeInnerEnv:
        def __init__(self):
            self.robots = [_FakeRobot()]
        def reset(self, **kwargs):
            return np.zeros(4), {}
        def step(self, action):
            return np.zeros(4), 1.0, True, False, {"success": True}
        @property
        def unwrapped(self):
            return self
        @property
        def _env(self):
            return self

    with tempfile.TemporaryDirectory() as tmpdir:
        import os as _os_module
        csv_path = _os_module.path.join(tmpdir, "concurrent_test.csv")

        def make_and_flush_episode(uid):
            fw = TransmissionEnvWrapper.__new__(TransmissionEnvWrapper)
            fw.diagnostic_log_path = csv_path
            fw.trajectory_save_dir = None
            fw._episode_diag_buffer = []
            fw._prev_contact_state = None
            fw._episode_true_success = None
            fw._episode_terminated_naturally = False
            fw.backlash_rad_fn = lambda: 0.05
            fw.extra_log_fields = {}
            fw.env = _FakeInnerEnv()
            fw._attach_to_current_robot = lambda: None
            fw.reset()
            fw.step(np.zeros(4))
            fw.reset()  # flush

        threads = [threading.Thread(target=make_and_flush_episode, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # 헤더가 정확히 한 번만 나타나야 하고, 모든 데이터 행이 파싱 가능해야 함
        with open(csv_path) as f:
            lines = f.readlines()
        header_lines = [l for l in lines if l.startswith("backlash_rad,")]
        assert len(header_lines) == 1, f"헤더가 정확히 1번만 나와야 하는데 {len(header_lines)}번 나옴"

        with open(csv_path) as f:
            reader = csv_module.DictReader(f)
            rows = list(reader)
        assert len(rows) == 10, f"10개 에피소드가 다 기록되어야 하는데 {len(rows)}개만 있음"
        for row in rows:
            assert row["true_success"] in ("True", "False"), (
                f"true_success 값이 손상됨(헤더가 데이터로 섞여들어간 경우 발생): {row['true_success']}"
            )
    print("OK: test_concurrent_csv_writes_do_not_corrupt_header")


if __name__ == "__main__":
    test_baseline_exact_passthrough()
    test_dead_zone_stops_wear()
    test_dict_array_parity()
    test_session_boundary_cooling()
    test_wear_resets_with_thermal_at_session_boundary()
    test_transmission_zero_torque_no_drift()
    test_transmission_actual_link_coupling()
    test_transmission_stationary_contact_persistence()
    test_transmission_backlash_width_scaling()
    test_transmission_sign_symmetry()
    test_transmission_timestep_invariance()
    test_transmission_multi_joint_independence()
    test_transmission_gap_no_load_transfer()
    test_wrapper_passthrough_mode_does_not_alter_action()
    test_transmission_wrapper_captures_true_success_flag()
    test_transmission_wrapper_saves_trajectory_npz()
    test_concurrent_csv_writes_do_not_corrupt_header()
    print("\n전부 통과")
