"""
Actuator-health-aware VLA 평가 프레임워크
================================================

이 파일은 두 세대의 구현을 담고 있다 -- 최종 논문 결과는 전부 CURRENT
구현(joint-torque-level co-simulated transmission model)에서 나왔고,
LEGACY 구현은 초기 설계 단계에서 폐기된 접근으로, 참고/재현성 목적으로만
남겨둔다. 논문 본문에는 CURRENT만 method로 설명해야 한다.

=== CURRENT: Joint-torque-level co-simulated transmission model ===

배경: 처음엔 policy action(Cartesian delta)에 직접 backlash/thermal 왜곡을
주는 방식(아래 LEGACY)으로 시작했으나, (1) 이게 실제 joint transmission
physics가 아니라 policy-level perturbation이라는 리뷰 지적, (2) MuJoCo XML
레벨 dual-joint 방식은 robosuite의 7-DOF 하드코딩 가정과 구조적으로 양립
불가능하다는 실측 확인을 거쳐, 최종적으로 다음 구조로 재설계함:

  robosuite OSC 컨트롤러가 계산한 실제 joint torque(single_arm.py의
  `self.torques = np.clip(torques, low, high)` 직후, sim.data.ctrl로 들어가기
  직전의 신호)를 가로채서 -> Python에서 관리하는 virtual motor-side state와
  실제 MuJoCo link-side state(sim.data.qpos/qvel) 사이의 spring-damper 접촉
  모델(3-state: FREE/POSITIVE_CONTACT/NEGATIVE_CONTACT)을 통과시킨 뒤 ->
  그 결과(gap 안에서는 무하중, 접촉 시에만 힘 전달)를 실제 MuJoCo에 전달.

  핵심 클래스:
    - JointTorqueTransmissionAdapter: co-simulated motor-link 모델 본체
    - attach_transmission_adapter: robosuite Robot 객체에 위 adapter를 연결
    - TransmissionEnvWrapper: env.reset()마다(robosuite가 매번 robot 객체를
      새로 만들기 때문에) adapter를 재연결하고, episode-level diagnostic을
      CSV/npz로 로깅하는 gym wrapper. 이게 실제로 rollout_policy.py가 쓰는
      진입점이다(LIBERO_JOINT_TRANSMISSION=1 환경변수로 활성화).

  Wear/thermal은 이 구조에서는 별도 클래스(WearModel/ThermalModel, 아래
  LEGACY 섹션에 정의됨)를 재사용하되, 실제 물리량(joint torque, joint
  velocity)을 입력으로 받도록 연결부만 다르다 -- 자세한 연결은
  attach_transmission_adapter와 TransmissionEnvWrapper.step()을 참고.

=== LEGACY: Action-space perturbation (초기 설계, 폐기됨) ===

목적(초기): LIBERO/robosuite 스타일 환경을 감싸서, 누적 에피소드 수(마모)와
세션 내 경과 시간(발열)에 따라 policy action에 직접 왜곡을 주입한다.

이 방식은 Cartesian end-effector delta(정책이 실제로 내는 action)에
backlash/thermal-scale을 직접 곱하는 구조였는데, 이후 "이건 관절(joint)
기어 유격이 아니라 임의의 좌표축에 히스테리시스를 씌운 것"이라는 물리적
타당성 문제가 제기되어 CURRENT 구조로 전환했다. DegradationInjectionWrapper
클래스가 이 방식의 구현체이며, `action_space_degradation_enabled=False`로
두면 이 클래스도 pass-through 모드로만 동작해서 순수 상태관리/로깅
용도로는 재사용 가능하다(WearModel/ThermalModel 자체는 CURRENT에서도
그대로 재사용됨).

두 채널(WearModel/ThermalModel 둘 다 CURRENT/LEGACY 공용):
  1. 마모(WearModel)   - 느린, 비가역적, 에피소드/사이클 누적 변수
                          Wiener-process-with-drift로 backlash 성장
  2. 발열(ThermalModel) - 빠른, 가역적, 세션 내 시간 변수
                          활성 시간에 오르고 휴지 시간에 식음, 토크 한계에 영향

이 파일은 GPU/LIBERO 없이도 더미 환경으로 로직을 검증할 수 있게
`__main__`에 테스트 하네스를 포함한다.
"""

import numpy as np
from collections import deque
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# 1) 마모 모델 — Wiener process with drift
# ---------------------------------------------------------------------------

@dataclass
class WearModelConfig:
    """
    관절별(Archard-linear) 마모 모델 설정.

    핵심 변경(2026-07-21 리뷰 반영): 마모는 "사이클 수"가 아니라
    실제 사용량(effort × velocity, Archard 방정식의 선형 하중×미끄럼거리 형태)에
    비례해서 매 스텝 누적된다. drift_per_cycle/diffusion_per_cycle/runin_*는
    구버전 호출부(이미 클러스터에 sed로 박아둔 코드)와의 호환을 위해 필드만
    남겨두고 내부 로직에서는 더 이상 쓰지 않는다(deprecated, 무해하게 무시됨).

    effort 정의: |action_j| (정규화된 커맨드 크기)를 토크/전류에 비례한다고
    가정. 이 가정이 실제로 맞는지는 사용하는 시뮬레이터의 action space
    설계(정규화 커맨드 vs. 실제 조인트 토크 vs. PD 출력)에 따라 다르므로,
    논문에는 이 가정을 명시적으로 한 문장 적어야 함(리뷰 반박 #3).
    """
    initial_backlash_deg: float = 0.05       # 초기 backlash (도 단위, 새 서보 기준 낮음)
    k_wear: float = 0.0                      # Archard 계수: backlash_deg += k_wear * |effort| * |velocity| * dt
                                              # 기본값 0 = 마모 없음(명시적으로 켜야 함, 베이스라인 검증 워크플로우 보존).
                                              # 실험에서 쓸 시작값 예시: 1e-4~1e-3 (실측 캘리브레이션 전 임시값)
    wear_arrhenius_alpha: float = 0.0        # 열-마모 결합 계수(Arrhenius 지수형). 0이면 결합 없음(기본 off).
                                              # exp(alpha * (T_j - T_ambient)) 형태로 k_wear에 곱해짐.
                                              # 실측 앵커 없는 유일한 파라미터라 alpha 자체를 스윕 대상으로 둘 것.
    # --- 아래는 구버전 Wiener-process 방식의 잔재 필드. 더 이상 쓰이지 않음(호환용) ---
    drift_per_cycle: float = 0.0             # deprecated, 무시됨
    diffusion_per_cycle: float = 0.0         # deprecated, 무시됨
    runin_fraction: float = 0.05             # deprecated, 무시됨
    runin_drift_multiplier: float = 3.0      # deprecated, 무시됨


class WearModel:
    """
    관절별 backlash를 Archard-linear 형태로 매 스텝 누적시킨다.
    n_joints는 첫 step() 호출 시 effort_arr의 shape로 자동 결정(lazy init) —
    호출부에서 action_dim을 미리 알 필요 없음.
    """

    def __init__(self, config: WearModelConfig, expected_total_cycles: int = 10000, seed: int = 0):
        self.cfg = config
        self.expected_total_cycles = expected_total_cycles  # deprecated, 호환용으로만 보관
        self.rng = np.random.default_rng(seed)
        self._backlash_deg = None  # lazy: 첫 step에서 np.ndarray(n_joints)로 초기화
        self.history = deque(maxlen=2000)  # 무한 증가 방지 — CSV 로깅이 진짜 기록이고 이건 디버깅용 최근 이력만

    def _ensure_init(self, n_joints: int):
        if self._backlash_deg is None:
            self._backlash_deg = np.full(n_joints, self.cfg.initial_backlash_deg, dtype=np.float64)

    def step(self, effort_arr: np.ndarray, velocity_arr: np.ndarray, temp_c_arr: np.ndarray = None,
              ambient_c: float = 25.0, dt: float = 1.0):
        """
        Archard-linear 마모 누적: Δbacklash = k_wear * |effort| * |velocity| * dt.
        temp_c_arr가 주어지고 wear_arrhenius_alpha != 0이면, 온도에 따라
        k_wear가 exp(alpha * ΔT)로 가속됨 (Arrhenius형 열-마모 결합).
        ambient_c는 반드시 ThermalModelConfig.ambient_temp_c와 같은 값을 넘길 것
        (호출부에서 self.thermal.cfg.ambient_temp_c로 명시 전달 — 하드코딩 금지).
        """
        effort_arr = np.abs(np.asarray(effort_arr, dtype=np.float64))
        velocity_arr = np.abs(np.asarray(velocity_arr, dtype=np.float64))
        self._ensure_init(len(effort_arr))

        k_wear_eff = self.cfg.k_wear
        if self.cfg.wear_arrhenius_alpha != 0.0 and temp_c_arr is not None:
            delta_t = np.asarray(temp_c_arr, dtype=np.float64) - ambient_c
            k_wear_eff = self.cfg.k_wear * np.exp(self.cfg.wear_arrhenius_alpha * delta_t)

        delta = k_wear_eff * effort_arr * velocity_arr * dt
        self._backlash_deg = np.maximum(0.0, self._backlash_deg + delta)
        self.history.append(self._backlash_deg.copy())

    def get_backlash_rad(self) -> np.ndarray:
        """관절별 backlash를 라디안 array로 반환. 아직 초기화 전이면 스칼라 0 반환(첫 스텝 pass-through용)."""
        if self._backlash_deg is None:
            return 0.0
        return np.deg2rad(self._backlash_deg)

    def reset_session(self):
        """
        세션(에피소드 그룹) 경계에서 호출 — 마모를 config의 initial_backlash_deg로 되돌린다.

        2026-08-04 발견된 문제 반영: 지금까지 wear는 절대 리셋 안 되고 rollout
        전체(n_episodes 전부)에 걸쳐 계속 누적되고 있었음 — "정적 스윕(각 k_wear
        값에서 독립적인 스냅샷)"이라고 생각하고 돌린 실험들이 실제로는 전부
        "누적 세션(짧은 연속 사용) 실험"이었다는 뜻. 둘 다 논문에 필요한 실험이라
        (정적 스윕=H1/M2, 누적 세션=leading indicator) 명시적으로 선택 가능하게 함.

        DegradationInjectionWrapper(..., episodes_per_session=N)에서 N=1이면 매
        에피소드마다 이게 호출되어 "정적 스윕"이 되고, N을 늘리면 그만큼 여러
        에피소드가 하나의 "연속 사용 세션"으로 묶여 마모가 누적됨(리얼한 사용 시나리오).
        """
        if self._backlash_deg is not None:
            self._backlash_deg = np.full_like(self._backlash_deg, self.cfg.initial_backlash_deg)
        self.history.clear()


# ---------------------------------------------------------------------------
# 2) 발열 모델 — 관절별 I²R 발열 + 냉각
# ---------------------------------------------------------------------------

@dataclass
class ThermalModelConfig:
    """
    관절별 열 모델 설정. C_j/k_cool_j는 이상적으로는 실제 액추에이터
    데이터시트(예: DYNAMIXEL stall current/weight)에서 유도해야 하지만,
    지금 시뮬(LIBERO=Franka, robocasa=PandaOmron)은 DYNAMIXEL이 아니라서
    아직은 role 기반 generic 비율로만 관절 간 상대적 차이를 준다 — 정확한
    수치는 Phase 1/2 실측(XL430, OMY DYNAMIXEL-Y) 도착 후 재캘리브레이션.

    heating_rate_c_per_step 필드명은 구버전 호출부와의 호환을 위해 유지하되,
    이제 I²R(effort의 제곱)에 곱해지는 k_heat 계수로 의미가 바뀌었음에 주의.
    """
    ambient_temp_c: float = 25.0
    heating_rate_c_per_step: float = 0.02    # I²R 발열 계수: k_heat * effort^2 (구버전과 필드명 호환)
    cooling_rate_c_per_step: float = 0.01    # 뉴턴 냉각 계수: k_cool * (T - T_ambient)
    thermal_cutoff_c: float = 70.0           # 이 온도 넘으면 토크 한계 발동
    torque_derate_start_c: float = 55.0      # 이 온도부터 서서히 토크 제한 시작
    max_torque_derate_fraction: float = 0.5  # cutoff에서 최대 몇 %까지 토크 깎이는지
    # 관절별 열용량 상대 비율(role 기반, generic). base~shoulder=크게(느리게 가열/냉각),
    # wrist~gripper=작게(빠르게 가열/냉각). 실제 액추에이터 스펙 도착 전 placeholder.
    joint_thermal_mass_profile: str = "linear_taper"  # "uniform" | "linear_taper"


class ThermalModel:
    """관절별로 독립적인 온도를 갖고, I²R 발열 + 뉴턴 냉각으로 갱신한다."""

    def __init__(self, config: ThermalModelConfig):
        self.cfg = config
        self._temp_c = None  # lazy init, np.ndarray(n_joints)
        self._C_rel = None   # 관절별 상대 열용량 (base=1.0 기준, wrist/gripper로 갈수록 작아짐)
        self.history = deque(maxlen=2000)  # 무한 증가 방지 — CSV 로깅이 진짜 기록이고 이건 디버깅용 최근 이력만
        self.unstable = False

    def _ensure_init(self, n_joints: int):
        if self._temp_c is None:
            self._temp_c = np.full(n_joints, self.cfg.ambient_temp_c, dtype=np.float64)
            if self.cfg.joint_thermal_mass_profile == "linear_taper" and n_joints > 1:
                # base(index 0, 열용량 큼=천천히) → wrist/gripper(마지막 index, 작음=빠르게), 4:1 비율.
                # 평균을 대략 1 근처로 잡아서, 기존(관절 무차별) 모델로 찾았던
                # heating_rate 보정값(~1.0~1.3 부근 전환구간)과 크기 스케일이 크게
                # 어긋나지 않게 함 — 그래도 재보정은 필요, 아래 설명 참고.
                self._C_rel = np.linspace(2.0, 0.5, n_joints)
            else:
                self._C_rel = np.ones(n_joints)

    @property
    def temp_c(self):
        """대표값(호환용) — 관절 중 최고 온도를 반환 (가장 먼저 derate 걸리는 지점이 병목이므로)."""
        if self._temp_c is None:
            return self.cfg.ambient_temp_c
        return float(np.max(self._temp_c))

    def step(self, effort_arr, dt: float = 1.0):
        """
        관절별 I²R 발열(effort^2에 비례) + 뉴턴 냉각.
        반환값: 관절별 torque_scale array (구버전은 스칼라였으나 이제 array).
        """
        if np.isscalar(effort_arr):
            effort_arr = np.array([effort_arr])
        effort_arr = np.abs(np.asarray(effort_arr, dtype=np.float64))
        self._ensure_init(len(effort_arr))

        # Explicit Euler로 dT/dt = -(k_cool/C)(T-Tamb)를 적분할 때 발산하지 않으려면
        # dt * k_cool / C <= 2 여야 함(리뷰 반박 #5의 진짜 수치안정성 조건).
        # 이전 버전엔 이걸 "dt/C <= 1"로 과보수적으로 클립해서 관절별 C 차등이
        # 다 뭉개지는 버그가 있었음 — 실제 조건으로 교체하고, 정상 범위에선
        # 관절별 시간상수 차이가 그대로 반영되게 함(경고만 발생, 강제 클립 안 함).
        tau = self._C_rel / max(self.cfg.cooling_rate_c_per_step, 1e-9)
        self.unstable = bool(dt > 2 * np.min(tau))  # print 대신 플래그로 노출 — CSV 로그에서 사후 필터링용
        dt_over_c = dt / np.maximum(self._C_rel, 1e-6)

        heat_in = self.cfg.heating_rate_c_per_step * (effort_arr ** 2)
        cool_out = self.cfg.cooling_rate_c_per_step * (self._temp_c - self.cfg.ambient_temp_c)
        self._temp_c = self._temp_c + dt_over_c * (heat_in - cool_out)
        self._temp_c = np.maximum(self.cfg.ambient_temp_c, self._temp_c)
        self.history.append(self._temp_c.copy())

        return self._get_torque_scale_array()

    def _get_torque_scale_array(self) -> np.ndarray:
        span = self.cfg.thermal_cutoff_c - self.cfg.torque_derate_start_c
        over = np.clip(self._temp_c - self.cfg.torque_derate_start_c, 0, span)
        derate = self.cfg.max_torque_derate_fraction * (over / max(span, 1e-6))
        return 1.0 - derate

    def get_temp_c_array(self):
        return self._temp_c if self._temp_c is not None else np.array([self.cfg.ambient_temp_c])

    def reset_session(self):
        """세션(에피소드 그룹) 경계에서 호출 — 발열은 가역적이라 초기화 가능하지만
        실제로는 완전 초기화 안 되고 잔열이 남는 경우도 있어 필요시 조정."""
        if self._temp_c is not None:
            self._temp_c = np.full_like(self._temp_c, self.cfg.ambient_temp_c)
        self.history = deque(maxlen=2000)  # 무한 증가 방지 — CSV 로깅이 진짜 기록이고 이건 디버깅용 최근 이력만


# ---------------------------------------------------------------------------
# 3) 결합 열화 주입 래퍼
# ---------------------------------------------------------------------------

try:
    import gymnasium as gym
    _GYM_BASE = gym.Wrapper
except ImportError:  # 로컬 스모크 테스트용 폴백 (gymnasium 없어도 동작)
    _GYM_BASE = object


class DegradationInjectionWrapper(_GYM_BASE):
    """
    Gymnasium API(5-tuple: obs, reward, terminated, truncated, info) 호환 래퍼.

    실제 LIBERO 연결 시 (rollout_policy.py):
        env = get_gym_env(env_name, env_idx, total_n_envs, robocasa_split=robocasa_split)
        env = DegradationInjectionWrapper(              # <- 이 줄만 추가
            env,
            WearModel(WearModelConfig(), expected_total_cycles=N_EPISODES),
            ThermalModel(ThermalModelConfig()),
        )
        env = VideoRecordingWrapper(...)   # 기존 코드 그대로
        env = MultiStepWrapper(...)        # 기존 코드 그대로

    벡터화(SyncVectorEnv/AsyncVectorEnv)되기 *전에* 개별 env를 감싸야
    병렬 env마다 독립적인 마모/발열 상태를 가짐 (의도된 설계 — replication 축).

    에피소드 종료(terminated or truncated)를 wrapper가 자동 감지해서
    별도 호출 없이 마모를 진행시킴 — rollout_policy.py 본체 수정 불필요.
    """

    def __init__(self, env, wear_model: "WearModel", thermal_model: "ThermalModel",
                 log_path: str = "degradation_episode_log.csv", episodes_per_session: int = 1,
                 action_space_degradation_enabled: bool = True):
        """
        action_space_degradation_enabled: True(기본값)이면 예전 방식대로 이
            wrapper가 gymnasium action에 직접 backlash/thermal-scale을 적용한다
            (기존 실험/회귀 재현용, 하위호환).
            False로 두면 이 wrapper는 action을 건드리지 않고 그대로 pass-through
            하며, wear/thermal 상태 관리와 로깅만 담당한다 -- 이 경우 실제
            backlash/thermal 주입은 JointTorqueTransmissionAdapter가 robosuite
            Robot 레벨(controller torque 이후)에서 대신 수행해야 한다.
            (2026-08-06 리뷰 반영: action-space 왜곡과 joint-torque transmission을
            동시에 켜두면 이중 적용되므로, 새 방식을 쓸 땐 반드시 이 플래그를 False로.)
        """
        if _GYM_BASE is not object:
            super().__init__(env)
        else:
            self.env = env
        self.wear = wear_model
        self.thermal = thermal_model
        self.episode_compensation_log = []
        self._backlash_state = None  # 이전 "출력측(follower)" 위치. 에피소드마다 리셋.
        self._dict_key_order = None  # dict action의 key 순서 고정 확인용
        self.log_path = log_path
        self._episode_idx = 0
        self._last_reward = None
        self._last_success = None
        self._last_terminated = None
        self.action_space_degradation_enabled = action_space_degradation_enabled
        # episodes_per_session=1이면 기존과 동일(에피소드마다 냉각) — 백워드 호환 기본값.
        # N으로 늘리면 "여러 에피소드를 연속 가동으로 취급"해서 발열이 세션 경계에서만
        # ambient로 리셋됨 — 마모(누적, 절대 리셋 안 됨)와의 비대칭을 없애서 H2(결합)를
        # 실제로 관찰 가능하게 만듦(2026-07-21 두 번째 리뷰 반영).
        self.episodes_per_session = max(1, episodes_per_session)

    # MultiStepWrapper 등 바깥 wrapper들이 env.action_space / env.observation_space를
    # 직접 참조하는데, gymnasium 버전에 따라 Wrapper의 __getattr__ 자동 전달이
    # 예상대로 안 먹는 경우가 있어 명시적으로 선언해서 확실하게 고정한다.
    @property
    def action_space(self):
        return self.env.action_space

    @property
    def observation_space(self):
        return self.env.observation_space

    def _flush_episode_log(self):
        """직전 에피소드의 compensation_margin/backlash/temp/success를 CSV로 기록.
        episode_length/success와의 크로스체크(리뷰 반박 #1)를 위해 별도 파일로 남긴다.
        rollout_policy.py 쪽 코드는 전혀 건드리지 않고, wrapper 스스로 기록한다.

        주의: n_episodes가 n_envs로 안 나눠떨어지거나, 벡터 env가 목표 개수를 채운
        직후 진행 중이던 에피소드를 강제 종료시키면 n_steps가 비정상적으로 짧은
        '잘린' 행이 생길 수 있다. 분석 시 terminated=False인 행(강제 종료로 추정)은
        제외할 것 — 이 컬럼으로 그 구분이 가능하다."""
        if not self.episode_compensation_log:
            return
        import csv
        import os

        write_header = not os.path.exists(self.log_path)
        with open(self.log_path, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow([
                    "episode_idx", "n_steps", "compensation_margin_mean",
                    "compensation_margin_max", "backlash_deg_final", "temp_c_final",
                    "success", "terminated_naturally", "thermal_unstable",
                ])
            log = self.episode_compensation_log
            backlash_arr = self.wear.get_backlash_rad()
            backlash_deg_max = float(np.rad2deg(np.max(backlash_arr))) if not np.isscalar(backlash_arr) else float(np.rad2deg(backlash_arr))
            writer.writerow([
                self._episode_idx,
                len(log),
                float(np.mean(log)),
                float(np.max(log)),
                backlash_deg_max,
                float(self.thermal.temp_c),
                self._last_success,
                self._last_terminated,
                getattr(self.thermal, "unstable", False),
            ])

    def reset(self, **kwargs):
        self._flush_episode_log()  # 직전 에피소드 기록 남기고 나서 리셋
        self._episode_idx += 1
        result = self.env.reset(**kwargs)
        # 세션 경계(episodes_per_session 배수)에서만 냉각+마모초기화 — episodes_per_session=1이면
        # 매 에피소드마다(=정적 스윕, 각 k_wear 값이 독립적인 스냅샷), N이면 N 에피소드
        # 연속 가동 후에만 초기화(=누적 세션, 실사용 시나리오). 2026-08-04 이전엔 wear가
        # 절대 리셋 안 됐던 버그가 있었음 — "정적 스윕"이라고 생각한 실험들이 실제로는
        # 전부 누적 세션이었다는 뜻. 지금부터 명시적으로 선택 가능.
        if (self._episode_idx - 1) % self.episodes_per_session == 0:
            self.thermal.reset_session()
            self.wear.reset_session()
        self.episode_compensation_log = []
        self._backlash_state = None
        self._dict_key_order = None
        # gymnasium: (obs, info) / 구버전 gym 폴백: obs만
        return result

    @staticmethod
    def _play_operator(u_arr: np.ndarray, backlash_rad: float, prev_state):
        """
        고전적인 backlash(play) 히스테리시스 연산자.

        u_arr: 이번 스텝 명령(입력측 — 모터가 지시받은 목표).
        prev_state: 직전 스텝의 출력측(follower, 실제 기어가 물려서 따라간 위치) 값.
        None이면 초기화(첫 스텝은 그대로 통과).

        같은 방향으로 backlash 폭(2*half)을 넘어서는 만큼만 출력측이 따라 움직이고,
        그 안쪽(dead zone)에서는 출력측이 그대로 멈춰 있음 — 방향 반전 직후 지연이
        생기는 실제 기어 유격의 핵심 특성. 매 스텝 독립 랜덤 노이즈와는 질적으로 다름.
        """
        u64 = u_arr.astype(np.float64)
        if prev_state is None:
            return u64.copy()
        half = np.broadcast_to(np.asarray(backlash_rad, dtype=np.float64) / 2.0, u64.shape)
        diff = u64 - prev_state
        new_state = prev_state.copy()
        upper_break = diff > half
        lower_break = diff < -half
        new_state[upper_break] = u64[upper_break] - half[upper_break]
        new_state[lower_break] = u64[lower_break] + half[lower_break]
        # dead zone 안(방향 유지 중 유격 폭 이내)이면 이전 값 그대로 유지 — 안 움직임
        return new_state

    def step(self, action):
        if not self.action_space_degradation_enabled:
            # pass-through 모드: action을 전혀 안 건드림. 실제 backlash/thermal 주입은
            # JointTorqueTransmissionAdapter가 robosuite Robot 레벨에서 담당한다.
            # 다만 세션/episode 관리, wear.get_backlash_rad() 등은 그쪽 adapter가
            # 이 wrapper의 self.wear/self.thermal 인스턴스를 공유해서 그대로 쓰면 됨
            # (reset()에서의 세션 경계 리셋 로직은 계속 이 wrapper가 담당).
            result = self.env.step(action)
            terminated = result[2] if len(result) == 5 else result[2]
            self._last_reward = result[1]
            if len(result) == 5:
                info = result[4]
            else:
                info = result[3]
            self._last_success = info.get("success", None) if isinstance(info, dict) else None
            self._last_terminated = bool(terminated)
            return result

        backlash_rad = self.wear.get_backlash_rad()  # 이번 스텝 "시작 시점"의 마모 상태

        if isinstance(action, dict):
            current_keys = list(action.keys())
            if self._dict_key_order is None:
                self._dict_key_order = current_keys
            else:
                assert current_keys == self._dict_key_order, (
                    f"dict action의 key 순서가 스텝마다 바뀌면 관절-backlash 매핑이 "
                    f"조용히 어긋남 — 이전: {self._dict_key_order}, 지금: {current_keys}"
                )
            arrs = {k: np.asarray(v).astype(np.float64) for k, v in action.items()}
            effort_concat = np.concatenate([np.abs(arrs[k]) for k in action.keys()])
            total_len = len(effort_concat)

            torque_scale_concat = self.thermal.step(effort_concat)

            # backlash_rad를 key별로 슬라이싱 (버그 수정: 예전엔 전체 길이를 그대로 넘겨서
            # key마다 shape가 안 맞으면 죽거나, 두 번째 key부터 잘못된 backlash를 썼음)
            backlash_concat = np.broadcast_to(np.atleast_1d(backlash_rad), (total_len,)) \
                if not (np.isscalar(backlash_rad) and backlash_rad == 0.0) else np.zeros(total_len)

            no_degradation = np.all(np.atleast_1d(backlash_rad) == 0.0) and np.all(torque_scale_concat == 1.0)

            degraded_action = {}
            compensation_margin = 0.0
            realized_velocity_parts = []
            if self._backlash_state is None:
                self._backlash_state = {}
            offset = 0
            for k, v_arr in arrs.items():
                n = len(v_arr)
                torque_scale_k = torque_scale_concat[offset:offset + n]
                backlash_k = backlash_concat[offset:offset + n]
                prev_state = self._backlash_state.get(k)

                if no_degradation:
                    new_state = v_arr.copy()
                    degraded_v = v_arr
                else:
                    new_state = self._play_operator(v_arr, backlash_k, prev_state)
                    degraded_v = new_state * torque_scale_k

                # 실제 follower 이동량(velocity) = 이번 스텝 실현된 위치 - 직전 스텝 실현된 위치.
                # dead zone 안에 갇혀 안 움직이면 velocity=0이 되어 마모가 안 쌓임 — 인과관계 수정.
                realized_velocity_parts.append(
                    np.zeros_like(v_arr) if prev_state is None else (new_state - prev_state)
                )
                self._backlash_state[k] = new_state
                compensation_margin += float(np.linalg.norm(v_arr - degraded_v))
                degraded_action[k] = degraded_v.astype(np.asarray(action[k]).dtype)
                offset += n

            realized_velocity_concat = np.concatenate(realized_velocity_parts)
            self.wear.step(effort_concat, realized_velocity_concat,
                            temp_c_arr=self.thermal.get_temp_c_array(),
                            ambient_c=self.thermal.cfg.ambient_temp_c)

        else:
            action_arr = np.asarray(action).astype(np.float64)
            effort_arr = np.abs(action_arr)
            torque_scale = self.thermal.step(effort_arr)

            no_degradation = np.all(np.atleast_1d(backlash_rad) == 0.0) and np.all(torque_scale == 1.0)
            prev_state = self._backlash_state

            if no_degradation:
                new_state = action_arr.copy()
                degraded_action = action_arr
            else:
                new_state = self._play_operator(action_arr, backlash_rad, prev_state)
                degraded_action = new_state * torque_scale

            realized_velocity = np.zeros_like(action_arr) if prev_state is None else (new_state - prev_state)
            self.wear.step(effort_arr, realized_velocity,
                            temp_c_arr=self.thermal.get_temp_c_array(),
                            ambient_c=self.thermal.cfg.ambient_temp_c)

            self._backlash_state = new_state
            compensation_margin = float(np.linalg.norm(action_arr - degraded_action))
            degraded_action = degraded_action.astype(np.asarray(action).dtype)

        self.episode_compensation_log.append(compensation_margin)

        result = self.env.step(degraded_action)

        # Gymnasium 5-tuple: (obs, reward, terminated, truncated, info)
        if len(result) == 5:
            obs, reward, terminated, truncated, info = result
            done = bool(terminated) or bool(truncated)
        else:  # 구버전 4-tuple 폴백: (obs, reward, done, info)
            obs, reward, done, info = result
            terminated, truncated = done, False

        backlash_deg_current = self.wear.get_backlash_rad()
        backlash_deg_current = float(np.rad2deg(np.max(backlash_deg_current))) if not np.isscalar(backlash_deg_current) else float(np.rad2deg(backlash_deg_current))

        info = dict(info)
        info['compensation_margin'] = compensation_margin
        info['backlash_deg'] = backlash_deg_current
        info['temp_c'] = self.thermal.temp_c
        info['torque_scale'] = float(np.min(torque_scale_concat)) if isinstance(action, dict) else float(np.min(torque_scale))

        # 에피소드 끝날 때 로깅용으로 마지막 상태 기억.
        # info에 'success' 키가 있으면 그걸 우선 쓰고(robocasa류), 없으면
        # reward > 0을 success proxy로 사용(LIBERO류는 성공 시 reward=1.0).
        self._last_reward = float(reward) if np.isscalar(reward) else None
        self._last_success = bool(info.get('success', self._last_reward is not None and self._last_reward > 0))
        # terminated=True면 태스크 자체 조건으로 자연 종료(성공 또는 실제 실패 판정),
        # truncated만 True면 max_episode_steps 도달 또는 외부 강제 종료 — 둘을 구분해서
        # 강제 절단(진행 중이던 에피소드가 n_episodes 목표 도달로 잘린 경우) 필터링에 사용.
        self._last_terminated = bool(terminated)

        # 마모는 이제 매 스텝 wear.step()에서 실사용량 기반으로 이미 누적됨 —
        # 구버전의 "에피소드 끝날 때 한 사이클" 방식(step_cycle)은 더 이상 필요 없음.

        if len(result) == 5:
            return obs, reward, terminated, truncated, info
        return obs, reward, done, info



# ---------------------------------------------------------------------------
# 3-b) Python-layer joint-torque transmission adapter (co-simulated motor-link)
# ---------------------------------------------------------------------------
#
# 배경: 1차 시도(2026-08-06)는 virtual motor state를 적분한 뒤 거기에
# _play_operator를 적용해서 "가짜 link_pos"를 만들고, 그 가짜 state로
# contact 여부를 binary 판정해서 torque를 on/off하는 방식이었음. 이건 실제
# MuJoCo joint(sim.data.qpos/qvel)를 전혀 입력받지 않는 완전 open-loop
# 구조라, 링크에 걸리는 gravity/contact/payload 하중이 전혀 반영 안 되고,
# 리뷰에서 "backlash transmission model이 아니라 방향반전에 반응하는
# torque gate"라고 정확히 지적받음 -> 전면 재설계.
#
# 재설계 핵심: motor-side는 여전히 Python에서 hidden state로 적분하지만,
# 이제 "link-side"는 가짜 변수가 아니라 실제 MuJoCo가 보고하는 진짜
# sim.data.qpos/qvel을 매 스텝 입력으로 받는다. motor와 link 사이의 상대
# 변위(delta)가 backlash half-width를 넘으면 spring-damper 형태의 접촉력이
# 발생하고, 이 힘이 (a) MuJoCo에 실제로 적용되는 torque이자 (b) motor
# 쪽에도 반작용(reaction torque)으로 되먹임된다. gap 안(|delta|<=half)에서는
# 접촉력이 0 -- 즉 진짜로 "허공에서 헛도는" 상태.
#
# 여전히 "정확한 gearbox dynamics"는 아니고(윤활/치형 형상/2관성 모델
# 수준의 정밀도는 없음), 대신 co-simulated reduced-order motor-transmission
# model이라고 부를 수 있는 최소 요건(실제 link 상태와의 결합, 양방향
# reaction force, gap 안에서 무하중)은 만족한다.

@dataclass
class TransmissionAdapterConfig:
    """Python-layer transmission adapter 설정.

    기본값은 Panda 관절(토크 최대 ~80Nm, base joint 관성 대략 수 kg*m^2) 스케일에
    맞춘 값이다. 2026-08-10에 toy model(토크 스케일 O(1))용 파라미터를 그대로
    실제 LIBERO/Panda에 연결했다가 motor_acc가 발산(overflow)하는 걸 발견하고
    수정함 -- 실제 배포 전엔 반드시 관절별(특히 wrist는 base보다 작음) 관성/
    토크한계에 맞게 캘리브레이션 필요."""
    motor_inertia: float = 1.0        # kg*m^2 오더 -- Panda 큰 관절 근사치. 실측/캘리브레이션 전 임시값.
                                      # 길이 n_joints 배열도 받음(관절별 값, 브로드캐스팅).
    motor_damping: float = 5.0        # 관성 스케일에 맞춰 비례 조정
    contact_stiffness: float = 5000.0  # Nm/rad 오더 -- 실제 토크(수십 Nm) 대비 너무 무르면 접촉이 안 걸림
    contact_damping: float = 50.0      # 접촉 시 진동 억제용


class ContactState:
    """flank 접촉 상태 3종. 순간적인 위치 비교가 아니라 이력을 기억하는
    상태머신으로 관리 -- 리뷰 지적(문제3) 반영: "flank에 눌린 채 정지"도
    접촉 유지로 인식해야 하므로, 위치뿐 아니라 그 접촉을 만든 힘의 방향도
    같이 봄(JointTorqueTransmissionAdapter.step 안에서 판정)."""
    FREE = 0
    POSITIVE_CONTACT = 1   # motor가 link보다 +half 이상 앞서서 positive flank를 미는 중
    NEGATIVE_CONTACT = 2   # motor가 link보다 -half 이상 뒤처져서 negative flank를 미는 중


class JointTorqueTransmissionAdapter:
    """
    Co-simulated motor-link transmission model.

    사용법 (매 physics step마다, robosuite Robot의 control() 호출 직후 --
    sim.data.ctrl 대입 직전에 끼움. robosuite 1.4는 control()을 물리 스텝마다
    부르므로 dt는 물리 스텝(0.002 s)이어야 한다):

        adapter = JointTorqueTransmissionAdapter(n_joints=7)
        adapter.reset(link_pos=current_qpos)   # 실제 초기 관절각으로 초기화
        ...
        tau_transmitted, diag = adapter.step(
            commanded_motor_torque=tau_from_osc,
            link_pos=sim.data.qpos[arm_qpos_ids],
            link_vel=sim.data.qvel[arm_qvel_ids],
            backlash_rad=backlash,
            dt=physics_dt,   # MuJoCo 물리 스텝(0.002 s). 정책 주기(0.05 s)가 아님 -- v0.1.1 버그
        )
        # sim.data.ctrl[actuator_ids] = tau_transmitted  (commanded torque 대신 이걸 사용)

    MuJoCo 모델(qpos/qvel/actuator 개수)은 전혀 안 바뀌므로 robosuite의
    robot_joints/Jacobian/mass_matrix/policy observation은 원래 그대로.
    """

    def __init__(self, n_joints: int, config: TransmissionAdapterConfig = None):
        self.n_joints = n_joints
        self.cfg = config or TransmissionAdapterConfig()
        self.motor_pos = None   # 실제 초기 link_pos로 초기화되어야 함 (reset() 필수)
        self.motor_vel = np.zeros(n_joints)
        self.contact_state = np.full(n_joints, ContactState.FREE, dtype=np.int8)

    def reset(self, link_pos: np.ndarray):
        """실제 MuJoCo 관절각으로 motor state를 초기화 -- 리뷰 지적(reset 문제)
        반영: 0으로 초기화하면 Franka 실제 초기자세(0이 아님)와 어긋나서 첫
        스텝부터 허위 delta가 생김."""
        link_pos = np.asarray(link_pos, dtype=np.float64)
        self.motor_pos = link_pos.copy()
        self.motor_vel = np.zeros(self.n_joints)
        self.contact_state = np.full(self.n_joints, ContactState.FREE, dtype=np.int8)

    def step(self, commanded_motor_torque: np.ndarray, link_pos: np.ndarray,
             link_vel: np.ndarray, backlash_rad, dt: float, n_substeps: int = 1):
        """
        commanded_motor_torque: OSC가 계산한 목표 joint torque (n_joints,) -- 모터에
            걸리는 명령. 이건 그대로 MuJoCo에 안 들어가고, transmission을 거친 뒤의
            tau_transmitted가 대신 들어간다.
        link_pos, link_vel: 실제 MuJoCo sim.data.qpos/qvel에서 읽은 진짜 관절 상태.
        backlash_rad: 현재 마모 상태의 backlash 전체 폭(total free play, WearModel에서 옴).
            접촉은 |delta| > backlash_rad/2에서 시작한다.
        dt: 이 호출이 적분할 시간. 물리 스텝마다 부르면 물리 스텝(0.002 s).
        n_substeps: dt를 이만큼 잘게 나눠서 적분(수치안정성, 리뷰 지적의 timestep
            문제 반영). 기본 1이면 그냥 한 번에.

        반환: (tau_transmitted, diagnostics) -- tau_transmitted를 sim.data.ctrl에 넣음.
        """
        if self.motor_pos is None:
            raise RuntimeError("reset(link_pos=...)를 먼저 호출해서 실제 관절각으로 초기화해야 함")

        tau_cmd = np.asarray(commanded_motor_torque, dtype=np.float64)
        q = np.asarray(link_pos, dtype=np.float64)
        qd = np.asarray(link_vel, dtype=np.float64)
        half = 0.5 * np.broadcast_to(np.asarray(backlash_rad, dtype=np.float64), q.shape)

        # backlash=0(또는 무시할 만큼 작음)이면 spring-damper 접촉 모델 자체를 건너뛰고
        # 완전 pass-through -- soft contact 모델은 stiffness가 유한한 이상 구조적으로
        # exact pass-through를 보장 못함(motor-link 사이 미세 delta가 항상 접촉력을
        # 만듦). "backlash=0이면 nominal benchmark 결과가 절대 안 바뀌어야 한다"는
        # 요구사항(이전 여러 리뷰에서 반복 강조)을 지키려면 여기서 명시적으로 분기해야 함.
        if np.all(half < 1e-12):
            self.motor_pos = q.copy()
            self.motor_vel = qd.copy()
            self.contact_state = np.full(self.n_joints, ContactState.FREE, dtype=np.int8)
            diagnostics = {
                "motor_pos": self.motor_pos.copy(), "motor_vel": self.motor_vel.copy(),
                "link_pos": q.copy(), "relative_displacement": np.zeros_like(q),
                "transmitted_torque": tau_cmd.copy(), "contact_state": self.contact_state.copy(),
            }
            return tau_cmd.copy(), diagnostics

        sub_dt = dt / n_substeps
        tau_transmitted = np.zeros_like(tau_cmd)

        for _ in range(n_substeps):
            delta = self.motor_pos - q          # motor가 link보다 얼마나 앞서/뒤처졌는지
            rel_vel = self.motor_vel - qd

            # 상태머신 갱신: 위치가 명확히 flank를 넘었으면 그 방향 접촉으로 전환,
            # gap 안(|delta|<half)으로 돌아오면 FREE로. (리뷰 지적 문제3 반영:
            # 정지 상태에서도 delta==half 근방에 계속 있으면 접촉 유지되도록
            # "<=" 포함 비교 + 이전 상태 유지 로직)
            newly_positive = delta >= half
            newly_negative = delta <= -half
            still_in_gap = (~newly_positive) & (~newly_negative)

            self.contact_state = np.where(newly_positive, ContactState.POSITIVE_CONTACT, self.contact_state)
            self.contact_state = np.where(newly_negative, ContactState.NEGATIVE_CONTACT, self.contact_state)
            self.contact_state = np.where(still_in_gap, ContactState.FREE, self.contact_state)

            # 접촉력(spring-damper) 계산 -- gap 안(FREE)이면 0
            tau_pos_flank = self.cfg.contact_stiffness * (delta - half) + self.cfg.contact_damping * rel_vel
            tau_neg_flank = self.cfg.contact_stiffness * (delta + half) + self.cfg.contact_damping * rel_vel

            tau_this_step = np.zeros_like(tau_cmd)
            is_pos = self.contact_state == ContactState.POSITIVE_CONTACT
            is_neg = self.contact_state == ContactState.NEGATIVE_CONTACT
            # positive flank의 접촉력은 link를 미는 방향(>=0)만 물리적으로 유효,
            # negative flank는 반대(<=0)만 -- sign clamp(리뷰의 수식 그대로)
            tau_this_step[is_pos] = np.maximum(0.0, tau_pos_flank[is_pos])
            tau_this_step[is_neg] = np.minimum(0.0, tau_neg_flank[is_neg])

            # motor 쪽은 명령 torque에서 접촉 반작용(-tau_this_step)과 자체 감쇠를 뺀 걸로 가속
            motor_acc = (tau_cmd - tau_this_step - self.cfg.motor_damping * self.motor_vel) / self.cfg.motor_inertia
            self.motor_vel = self.motor_vel + motor_acc * sub_dt
            self.motor_pos = self.motor_pos + self.motor_vel * sub_dt

            tau_transmitted = tau_this_step  # 마지막 substep 값을 최종으로 사용

        diagnostics = {
            "motor_pos": self.motor_pos.copy(),
            "motor_vel": self.motor_vel.copy(),
            "link_pos": q.copy(),
            "relative_displacement": self.motor_pos - q,
            "transmitted_torque": tau_transmitted.copy(),
            "contact_state": self.contact_state.copy(),
        }
        return tau_transmitted, diagnostics


def attach_transmission_adapter(robot, adapter: "JointTorqueTransmissionAdapter",
                                  backlash_rad_fn, physics_dt: float = None, n_substeps: int = 25):
    """
    robosuite Robot 객체(robot)에 JointTorqueTransmissionAdapter를 연결한다.

    robot.control()을 감싸서(monkey-patch), 원본 control()이 계산한
    self.torques(=commanded joint torque, single_arm.py에서 확인된
    "np.clip(torques, low, high) 직후 sim.data.ctrl로 그대로 들어가는" 물리량)를
    가로채, transmission adapter를 통과시킨 뒤 결과를 다시 sim.data.ctrl에 덮어쓴다.

    2026-08-10 리뷰 지적: "monkey patch는 smoke test까지만 권장, 최종 실험
    코드는 fork/subclass가 재현성이 좋다"는 의견 있었음. 지금은 실험 반복
    주기가 빨라야 하는 단계라 monkey-patch를 유지하되, 이 함수 하나로 로직을
    모아둬서(1) 여러 env/여러 실험에서 재사용 가능하고 (2) 나중에 subclass로
    옮길 때 이 함수 내용만 옮기면 되게 최소화해둠.

    backlash_rad_fn: 인자 없이 호출하면 현재 backlash_rad(스칼라 또는 배열)를
        반환하는 콜러블. 보통 `wear_model.get_backlash_rad`를 넘기면 됨 --
        매 스텝 최신 마모 상태를 반영하기 위해 콜러블로 받음(고정값 아님).
        backlash_rad는 전체 유격 폭(total free play)이다. 접촉은 |delta| > backlash_rad/2
        에서 시작한다(JointTorqueTransmissionAdapter.step의 half = 0.5*b).
    physics_dt: 어댑터가 한 번 호출될 때 적분하는 시간. None이면 MuJoCo 물리
        스텝(robot.sim.model.opt.timestep, LIBERO/robosuite 기본 0.002 s).
    n_substeps: 물리 스텝 하나를 다시 쪼개는 수. 기본 25. 유격≈0에서 25/50/100이
        1 mm 안으로 수렴함(2026-12-22 확인).

    2026-12-22 정정 (v0.1.1 버그): 예전에는 dt 기본값이 1/control_freq(0.05 s)였다.
    그런데 robosuite 1.4는 env.step() 한 번에 robot.control()을 물리 스텝마다,
    즉 control_timestep/model_timestep = 25번 부른다(MujocoEnv.step의 for 루프).
    그래서 0.05 s마다 모터 모델이 1.25 s를 적분했다(25배). 이 함수는 호출될 때마다
    물리 스텝 하나만큼만 적분해야 한다. 아래에서 env.step() 하나 동안 적분한 시간의
    합(phys_t_integrated)을 진단값으로 남기므로, 로그만으로도 0.05 s인지 확인할 수 있다.

    반환: detach 함수 -- 호출하면 robot.control을 원본으로 복구.
    """
    if physics_dt is None:
        physics_dt = float(robot.sim.model.opt.timestep)

    adapter.reset(link_pos=robot._joint_positions)
    _orig_control = robot.control
    n_j = adapter.n_joints
    # 정책 스텝(env.step) 하나 동안의 물리 스텝 단위 누적값. robosuite는 env.step()의
    # 첫 물리 스텝에서만 policy_step=True로 부른다.
    acc = {"t": 0.0, "n": 0, "contact": 0, "reversals": 0}
    last_nonfree = np.full(n_j, ContactState.FREE, dtype=np.int8)  # 에피소드 전체에서 유지

    def _patched_control(action, policy_step=False):
        _orig_control(action, policy_step=policy_step)
        if policy_step:
            acc.update(t=0.0, n=0, contact=0, reversals=0)
        commanded = robot.torques.copy()
        link_pos = robot._joint_positions
        link_vel = robot._joint_velocities
        backlash_rad = backlash_rad_fn()
        tau_transmitted, diagnostics = adapter.step(
            commanded_motor_torque=commanded,
            link_pos=link_pos, link_vel=link_vel,
            backlash_rad=backlash_rad, dt=physics_dt, n_substeps=n_substeps,
        )
        robot.sim.data.ctrl[robot._ref_joint_actuator_indexes] = tau_transmitted
        # 물리 스텝 단위 반전/접촉 집계 (v0.1.1은 정책 스텝 마지막 상태만 봐서
        # 정책 스텝 사이의 반전을 놓쳤음)
        state = diagnostics["contact_state"]
        nonfree = state != ContactState.FREE
        flipped = nonfree & (last_nonfree != ContactState.FREE) & (state != last_nonfree)
        acc["reversals"] += int(np.sum(flipped))
        last_nonfree[nonfree] = state[nonfree]
        acc["contact"] += int(np.sum(nonfree))
        acc["t"] += physics_dt
        acc["n"] += 1
        diagnostics["phys_t_integrated"] = acc["t"]
        diagnostics["phys_n_calls"] = acc["n"]
        diagnostics["phys_reversals"] = acc["reversals"]
        diagnostics["phys_contact_frac"] = acc["contact"] / (acc["n"] * n_j)
        # generic trajectory feature(action 크기/TV, joint velocity RMS, EE 경로) 계산용
        # 원재료도 같이 남김 -- transmission-specific feature(contact_ratio 등)가 진짜
        # 유효한 정보인지, 아니면 그냥 흔한 trajectory summary로도 되는지 비교하기 위함
        # (2026-08-11 리뷰 지적 반영).
        diagnostics["action"] = np.asarray(action, dtype=np.float64).copy()
        diagnostics["joint_vel"] = link_vel.copy()
        try:
            diagnostics["ee_pos"] = robot.controller.ee_pos.copy()
        except Exception:
            diagnostics["ee_pos"] = None
        robot._last_transmission_diagnostics = diagnostics  # 로깅용으로 남겨둠

    robot.control = _patched_control

    def detach():
        robot.control = _orig_control

    return detach


class TransmissionEnvWrapper(_GYM_BASE):
    """
    attach_transmission_adapter()를 env 생성 시 딱 한 번만 호출하면 되는 줄 알았으나,
    실측 결과 robosuite/LIBERO는 env.reset() 호출마다 robot 객체(및 그 안의
    control 메서드)를 완전히 새로 만든다는 게 확인됨(2026-08-10) -- 즉 예전
    "env_fn() 시점에 한 번 attach" 방식은 실제로는 rollout_policy.py가 처음
    reset()을 호출하는 순간 patch가 통째로 사라지는 조용한 실패였음(에러도 안
    나고, backlash를 아무리 올려도 효과가 전혀 안 보이는 형태로 나타남 --
    처음 스윕에서 이 현상 관찰 후 원인 추적해서 발견).

    해결: 이 wrapper가 매 reset() 직후 새로 생성된 robot 객체를 찾아서 다시
    attach_transmission_adapter()를 호출한다. adapter 객체 자체(마모 상태
    등)는 재사용하되, adapter.reset(link_pos=...)로 새 초기 자세를 반영한다.
    """

    def __init__(self, env, backlash_rad_fn, config: "TransmissionAdapterConfig" = None,
                 n_substeps: int = 25, diagnostic_log_path: str = None, extra_log_fields: dict = None,
                 trajectory_save_dir: str = None, trajectory_save_prefix: str = "episode"):
        """
        diagnostic_log_path: None이 아니면, 매 에피소드 종료 시 아래 요약 통계를
            이 CSV 경로에 append한다(리뷰 지적 반영: severity parameter가 실제로
            monotonic한 severity를 만드는지 검증하려면 success rate만으로는
            부족하고, transmission 내부 상태 통계가 필요함).
            - contact_ratio: 전체 스텝 중 FREE가 아니었던(=접촉 중이었던) 비율
            - mean_abs_transmitted_torque, rms_transmitted_torque
            - mean_abs_relative_displacement (motor-link 괴리, backlash 실사용 정도)
            - reversal_count: contact_state가 POSITIVE<->NEGATIVE로 전환된 횟수
              (방향반전이 실제로 몇 번 gap을 만들었는지)
        extra_log_fields: 매 diagnostic row에 그대로 추가할 고정 메타데이터 dict.
            예: {"n_action_steps": 8} -- causal mediation 분석(n_action_steps ->
            reversal_rate -> success)을 하려면 CSV에 n_action_steps가 있어야 하는데,
            2026-08-11까지는 이게 누락되어 있어서 사후에 순서로 역추적해야 했음
            (오차 위험) -> 이후로는 실행 시점에 명시적으로 기록.
        trajectory_save_dir: None이 아니면, 매 에피소드의 원본(스텝별) 시계열을
            <dir>/<prefix>_<episode_idx>.npz로 저장한다 -- 요약 통계(diagnostic_log_path)와
            달리 시계열 자체를 보존해서, 하드웨어(XL330) replay 검증(H2)에 쓸 수 있게 함.
            저장 키: commanded_torque, transmitted_torque, link_pos, link_vel,
            relative_displacement, contact_state (전부 (T, n_joints) 배열).
        """
        if _GYM_BASE is not object:
            super().__init__(env)
        else:
            self.env = env
        self.backlash_rad_fn = backlash_rad_fn
        self.config = config or TransmissionAdapterConfig()
        self.n_substeps = n_substeps
        self.extra_log_fields = extra_log_fields or {}
        self.adapter = None
        self._detach = None
        self.diagnostic_log_path = diagnostic_log_path
        self._episode_diag_buffer = []  # 이번 에피소드의 매 스텝 diagnostics 누적
        self._prev_contact_state = None  # reversal 카운트용
        self._episode_true_success = None  # env info의 진짜 success flag(2026-08-10 리뷰 반영)
        self._episode_terminated_naturally = False
        self._episode_seed = None
        self.trajectory_save_dir = trajectory_save_dir
        self.trajectory_save_prefix = trajectory_save_prefix
        self._episode_counter = 0
        import uuid as _uuid
        self._instance_uid = _uuid.uuid4().hex[:8]  # 병렬 env 파일명 충돌 방지용 고유 id

    @property
    def action_space(self):
        return self.env.action_space

    @property
    def observation_space(self):
        return self.env.observation_space

    def _attach_to_current_robot(self):
        if self._detach is not None:
            self._detach()  # 이전 robot 객체의 patch 해제(메모리 누수/이중patch 방지)
        robot = self.env.unwrapped._env.robots[0]
        n_arm_joints = len(robot._ref_joint_pos_indexes)
        self.adapter = JointTorqueTransmissionAdapter(n_joints=n_arm_joints, config=self.config)
        self._detach = attach_transmission_adapter(
            robot, self.adapter, backlash_rad_fn=self.backlash_rad_fn, n_substeps=self.n_substeps
        )

    def _flush_episode_diagnostics(self):
        if not self._episode_diag_buffer:
            self._prev_contact_state = None
            return
        if self.diagnostic_log_path is None and self.trajectory_save_dir is None:
            self._episode_diag_buffer = []
            self._prev_contact_state = None
            return
        import csv
        import os as _os

        def _summarize(buf):
            """buf(스텝 리스트)로부터 요약 통계 dict 반환 -- prefix-K와 full-episode에 재사용."""
            if not buf:
                return None
            transmitted = np.concatenate([d["transmitted_torque"] for d in buf])
            reldisp = np.concatenate([d["relative_displacement"] for d in buf])
            contact = np.stack([d["contact_state"] for d in buf])

            contact_ratio = float(np.mean(contact != ContactState.FREE))
            mean_abs_torque = float(np.mean(np.abs(transmitted)))
            rms_torque = float(np.sqrt(np.mean(transmitted ** 2)))
            mean_abs_reldisp = float(np.mean(np.abs(reldisp)))

            reversal_count = 0
            for j in range(contact.shape[1]):
                seq = contact[:, j]
                nonzero = seq[seq != ContactState.FREE]
                if len(nonzero) > 1:
                    reversal_count += int(np.sum(nonzero[1:] != nonzero[:-1]))
            # reversal_rate: 리뷰 지적(episode 길이에 비례해서 누적되는 raw count는
            # outcome leakage 소지) 반영 -- 관측 시간으로 정규화한 rate도 같이 남김
            n_steps = len(buf)
            reversal_rate = reversal_count / max(n_steps, 1)

            # v0.1.2: 물리 스텝 단위 집계(정책 스텝 사이의 반전까지 셈)와 적분 시간 점검.
            # adapter_time_per_step은 robosuite control_timestep(0.05 s)과 같아야 한다.
            phys = {}
            if "phys_t_integrated" in buf[0]:
                phys_rev = int(sum(d["phys_reversals"] for d in buf))
                phys["reversal_count_phys"] = phys_rev
                phys["reversal_rate_phys"] = phys_rev / max(n_steps, 1)
                phys["contact_ratio_phys"] = float(np.mean([d["phys_contact_frac"] for d in buf]))
                phys["adapter_time_per_step"] = float(np.mean([d["phys_t_integrated"] for d in buf]))
                phys["adapter_calls_per_step"] = float(np.mean([d["phys_n_calls"] for d in buf]))

            # generic trajectory feature (2026-08-11 리뷰 지적: transmission-specific
            # feature가 그냥 흔한 trajectory summary보다 정말 더 유효한 정보를 주는지
            # 비교하려면 이 baseline이 필요함)
            generic = {}
            if buf[0].get("action") is not None:
                actions = np.stack([d["action"] for d in buf])  # (T, action_dim)
                generic["mean_action_magnitude"] = float(np.mean(np.linalg.norm(actions, axis=-1)))
                if len(actions) > 1:
                    generic["action_total_variation"] = float(
                        np.mean(np.linalg.norm(np.diff(actions, axis=0), axis=-1))
                    )
                else:
                    generic["action_total_variation"] = 0.0
            if buf[0].get("joint_vel") is not None:
                joint_vels = np.stack([d["joint_vel"] for d in buf])  # (T, n_joints)
                generic["joint_vel_rms"] = float(np.sqrt(np.mean(joint_vels ** 2)))
            if buf[0].get("ee_pos") is not None:
                ee_positions = np.stack([d["ee_pos"] for d in buf if d.get("ee_pos") is not None])
                if len(ee_positions) > 1:
                    step_displacements = np.linalg.norm(np.diff(ee_positions, axis=0), axis=-1)
                    # 2026-08-12 리뷰 지적(feature leakage audit) 반영: 다른 generic
                    # feature(mean_action_magnitude, action_total_variation, joint_vel_rms)는
                    # 전부 mean/RMS라 자동으로 duration 정규화가 되는데, ee_path_length만
                    # np.sum(누적 총합)이라 유일하게 정규화가 안 됐었음 -- 에피소드가
                    # 길수록(특히 720스텝 타임아웃까지 간 실패 에피소드) 값이 커지는
                    # 구조적 편향이 있어서, "동작의 격렬함"이 아니라 "에피소드가 얼마나
                    # 오래 지속됐는지"를 몰래 담고 있었을 위험. per-step 평균으로 교체.
                    generic["ee_path_length"] = float(np.mean(step_displacements))  # per-step 평균(정규화됨) -- 이게 모델에 쓰이는 주 feature
                    generic["ee_path_length_cumulative"] = float(np.sum(step_displacements))  # 참고용 원본(비교/투명성 목적)
                else:
                    generic["ee_path_length"] = 0.0
                    generic["ee_path_length_cumulative"] = 0.0

            return {
                "n_steps": n_steps,
                "contact_ratio": contact_ratio,
                "mean_abs_transmitted_torque": mean_abs_torque,
                "rms_transmitted_torque": rms_torque,
                "mean_abs_relative_displacement": mean_abs_reldisp,
                "reversal_count": reversal_count,
                "reversal_rate": reversal_rate,
                **phys,
                **generic,
            }

        full = _summarize(self._episode_diag_buffer)
        row = {
            "backlash_rad": self.backlash_rad_fn(),
            "reset_seed": self._episode_seed,  # v0.1.2: 에피소드별 시드(reset(seed=...)로 받은 값)
            # 리뷰 지적(outcome leakage) 반영: n_steps<720 proxy가 아니라 env가
            # 실제로 보고한 success. None이면(정보 자체가 안 들어온 태스크) 결측으로 남김.
            "true_success": self._episode_true_success,
            "terminated_naturally": self._episode_terminated_naturally,
            **self.extra_log_fields,  # 예: n_action_steps -- causal mediation 분석용
            **full,
        }
        # prefix-K 분석용: 첫 50/100/200스텝만으로 계산한 통계도 같이 남김
        # (리뷰 지적: full-episode feature는 이미 실패해서 허우적거린 뒤의 행동까지
        # 포함하는 post-treatment 변수라 outcome leakage 소지 -- prefix는 그 문제를 줄임)
        for K in (50, 100, 200):
            prefix_summary = _summarize(self._episode_diag_buffer[:K])
            if prefix_summary is not None:
                for k, v in prefix_summary.items():
                    row[f"prefix{K}_{k}"] = v

        if self.diagnostic_log_path is not None:
            # 2026-08-13 버그 수정: n_envs>1로 병렬 실행하면 여러 TransmissionEnvWrapper
            # 인스턴스(별도 프로세스)가 거의 동시에 이 코드를 실행하는데, 기존 코드는
            # "파일 존재 확인"과 "헤더 쓰기"가 원자적이지 않아서, 여러 프로세스가
            # 동시에 "파일이 아직 없다"고 판단하고 각자 헤더를 써버리는 race condition이
            # 있었음 -- 그 결과 CSV 중간에 헤더 줄("true_success" 등)이 데이터 행처럼
            # 끼어드는 손상이 실제로 발생함(replicate3 SCENE4 파일에서 발견, true_success
            # 컬럼에 문자열 'true_success' 자체가 값으로 섞여 들어가 dtype이 깨짐).
            # fcntl.flock으로 파일 전체를 잠그고 그 안에서 존재확인+헤더+데이터쓰기를
            # 원자적으로 처리해서 해결.
            import fcntl
            _os.makedirs(_os.path.dirname(self.diagnostic_log_path) or ".", exist_ok=True)
            # 리뷰 지적 반영: 에피소드가 50/100/200스텝보다 짧으면 해당 prefix 컬럼이
            # row에 아예 없을 수 있어서(row.keys()가 에피소드마다 다를 수 있음),
            # DictWriter가 첫 행 기준으로 fieldnames를 고정하면 이후 다른 키 조합의
            # 행에서 에러가 나거나 조용히 깨질 위험이 있음 -- 항상 예측 가능한 전체
            # 컬럼 목록을 고정해서 사용하고, extrasaction/restval로 방어.
            full_fieldnames = (
                ["backlash_rad", "reset_seed", "true_success", "terminated_naturally"]
                + list(self.extra_log_fields.keys())
                + list(full.keys())
                + [f"prefix{K}_{k}" for K in (50, 100, 200) for k in full.keys()]
            )
            with open(self.diagnostic_log_path, "a", newline="") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)  # 배타적 락 -- 다른 프로세스는 대기
                try:
                    f.seek(0, _os.SEEK_END)
                    file_is_empty = f.tell() == 0
                    writer = csv.DictWriter(f, fieldnames=full_fieldnames, extrasaction="ignore", restval="")
                    if file_is_empty:
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)

        if self.trajectory_save_dir is not None:
            # Priority 4(하드웨어 H2 replay 검증)용: 요약 통계가 아니라 스텝별 원본
            # 시계열 자체를 저장. commanded_torque는 diagnostics에 없으므로(step()에서
            # transmitted_torque만 저장했음) 여기선 transmitted_torque를 실제로 로봇에
            # 들어간 값으로 사용 -- XL330 replay 시 이 값을 그대로 재생하면 됨.
            #
            # 2026-08-12 버그 수정: rollout_policy.py가 n_envs>1로 여러 벡터 env를
            # 병렬 실행하면, 각 env마다 별도 TransmissionEnvWrapper 인스턴스가 생기고
            # 각자 _episode_counter가 0부터 독립적으로 셈 -> 여러 env가 동시에 같은
            # 파일명(prefix_0000.npz 등)을 써서 서로 덮어씀(20 에피소드였는데 5개만
            # 남았던 원인). 인스턴스 고유 id(uuid)를 파일명에 섞어서 충돌 방지.
            _os.makedirs(self.trajectory_save_dir, exist_ok=True)
            transmitted = np.stack([d["transmitted_torque"] for d in self._episode_diag_buffer])
            link_pos_seq = np.stack([d["link_pos"] for d in self._episode_diag_buffer])
            reldisp_seq = np.stack([d["relative_displacement"] for d in self._episode_diag_buffer])
            contact_seq = np.stack([d["contact_state"] for d in self._episode_diag_buffer])
            save_path = _os.path.join(
                self.trajectory_save_dir,
                f"{self.trajectory_save_prefix}_{self._instance_uid}_{self._episode_counter:04d}.npz",
            )
            np.savez(
                save_path,
                transmitted_torque=transmitted,
                link_pos=link_pos_seq,
                relative_displacement=reldisp_seq,
                contact_state=contact_seq,
                backlash_rad=np.asarray(self.backlash_rad_fn()),
                true_success=np.asarray(self._episode_true_success if self._episode_true_success is not None else -1),
            )
            self._episode_counter += 1

        self._episode_diag_buffer = []
        self._prev_contact_state = None

    def reset(self, **kwargs):
        self._flush_episode_diagnostics()  # 직전 에피소드 통계 남기고 나서 리셋
        self._episode_seed = kwargs.get("seed")  # 없으면 None(CSV에는 빈칸)
        result = self.env.reset(**kwargs)
        self._attach_to_current_robot()  # reset마다 새 robot에 재연결
        self._episode_true_success = None  # 이번 에피소드의 "진짜" success flag (env info에서)
        self._episode_terminated_naturally = False
        return result

    def step(self, action):
        result = self.env.step(action)
        # gymnasium(obs, reward, terminated, truncated, info) 5-tuple 또는
        # 구버전 gym(obs, reward, done, info) 4-tuple 둘 다 대응
        if len(result) == 5:
            obs, reward, terminated, truncated, info = result
        else:
            obs, reward, terminated, info = result
            truncated = False

        # 2026-08-10 리뷰 지적(outcome leakage) 반영: n_steps<720 같은 proxy가 아니라
        # env가 실제로 보고하는 success를 써야 함. LIBERO/robosuite info 딕셔너리에
        # "success" 키가 있으면 그걸 최종값으로 남긴다(마지막으로 관측된 값이 최종
        # 에피소드 결과).
        if isinstance(info, dict) and "success" in info:
            self._episode_true_success = bool(info["success"])
        if terminated:
            self._episode_terminated_naturally = True

        robot = self.env.unwrapped._env.robots[0]
        diag = getattr(robot, "_last_transmission_diagnostics", None)
        if diag is not None:
            diag = dict(diag)  # 원본 dict를 다른 코드가 나중에 mutate해도 안전하게 복사
            diag["step_idx"] = len(self._episode_diag_buffer)  # prefix-K 분석용 스텝 인덱스
            self._episode_diag_buffer.append(diag)
        return result


# ---------------------------------------------------------------------------
# 4) 더미 환경 — GPU/LIBERO 없이 로직 검증용
# ---------------------------------------------------------------------------

class DummyManipulationEnv:
    """
    LIBERO 인터페이스를 흉내낸 최소 더미 환경.
    실제 물리 없이, action이 목표에 얼마나 가까운지로 성공 여부를 판정.
    """

    def __init__(self, action_dim=7, max_steps=50, success_threshold=0.15):
        self.action_dim = action_dim
        self.max_steps = max_steps
        self.success_threshold = success_threshold
        self.target = None
        self.state = None
        self.t = 0

    def reset(self):
        self.target = np.random.uniform(-1, 1, size=self.action_dim)
        self.state = np.zeros(self.action_dim)
        self.t = 0
        return self.state.copy()

    def step(self, action):
        self.state = self.state + 0.3 * (action - self.state)  # 단순 1차 추종
        self.t += 1
        dist = np.linalg.norm(self.state - self.target)
        done = dist < self.success_threshold or self.t >= self.max_steps
        success = dist < self.success_threshold
        reward = 1.0 if success else 0.0
        return self.state.copy(), reward, done, {'success': success, 'dist': dist}


# ---------------------------------------------------------------------------
# 5) 테스트 하네스 — 로컬에서 바로 실행 가능
# ---------------------------------------------------------------------------

def run_smoke_test(n_episodes: int = 200, steps_per_episode: int = 20, print_every: int = 20):
    """
    베이스라인(열화 없음) vs 결합 열화(H1+H2) 비교를 더미 환경으로 빠르게 확인.
    실제 검증 목적이 아니라, "코드가 의도대로 동작하는가"를 보는 스모크 테스트.
    """
    print("=== 베이스라인 (열화 없음) ===")
    env = DummyManipulationEnv()
    successes = 0
    for ep in range(n_episodes):
        obs = env.reset()
        for _ in range(steps_per_episode):
            action = env.target + np.random.normal(0, 0.05, size=env.action_dim)  # 거의 정답에 가까운 정책 흉내
            obs, reward, done, info = env.step(action)
            if done:
                break
        successes += info['success']
    print(f"success rate: {successes / n_episodes:.2%}\n")

    print("=== 결합 열화 주입 (마모+발열) ===")
    env = DummyManipulationEnv()
    wear = WearModel(WearModelConfig(), expected_total_cycles=n_episodes)
    thermal = ThermalModel(ThermalModelConfig())
    wrapped = DegradationInjectionWrapper(env, wear, thermal)

    successes = 0
    for ep in range(n_episodes):
        obs = wrapped.reset()
        ep_margin = []
        for _ in range(steps_per_episode):
            action = env.target + np.random.normal(0, 0.05, size=env.action_dim)
            obs, reward, done, info = wrapped.step(action)  # 4-tuple 폴백 경로 (DummyEnv 기준)
            ep_margin.append(info['compensation_margin'])
            if done:
                break
        # 마모 사이클 진행은 이제 wrapper.step() 내부에서 done 감지 시 자동 처리됨
        successes += info['success']

        if (ep + 1) % print_every == 0:
            recent_success_rate = successes / (ep + 1)
            print(
                f"ep {ep+1:4d} | success_rate(so far)={recent_success_rate:.2%} | "
                f"backlash={info['backlash_deg']:.3f}deg | "
                f"temp={thermal.temp_c:.1f}C | "
                f"avg_compensation_margin={np.mean(ep_margin):.4f}"
            )

    print(f"\n최종 success rate: {successes / n_episodes:.2%}")
    print("→ success rate가 끝까지 안 떨어지는데 backlash/temp/compensation_margin은")
    print("  계속 오른다면, 그게 바로 H1(masking) 패턴이 코드에서 재현된 거예요.")
    print("  실제로 success rate가 갑자기 꺾이는 지점이 있으면 collapse 지점 후보.")


if __name__ == "__main__":
    run_smoke_test()
