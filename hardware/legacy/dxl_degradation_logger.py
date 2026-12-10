"""
DYNAMIXEL XL430-W250-T 마모/발열 실험용 로깅 스크립트
=======================================================

U2D2를 통해 여러 서보(데이지체인)를 폴링하면서
온도 / 전류(load) / 포지션(command vs present) 을 연속으로 CSV에 기록한다.

구성:
  1. continuous_logging()  -> 1Hz(기본) 연속 로깅. Phase 1의 메인 데이터 소스.
  2. manual_backlash_check() -> 일 1회 정도 수동으로 실행하는 정밀 backlash 측정.
     command position을 반대 방향으로 미세하게 움직여서 dead-zone(유격) 각도를 잰다.

필요 패키지:
  pip install dynamixel-sdk

사용 전 확인할 것:
  - PORT: U2D2가 잡히는 포트명 (Windows: 'COM3' 등, Linux/Mac: '/dev/ttyUSB0' 등)
  - BAUDRATE: XL430 기본 57600 (필요시 변경 가능)
  - SERVO_IDS: 데이지체인에 연결된 서보 ID 목록 (공장출고 기본값은 보통 1번,
    여러 개 쓸 거면 DYNAMIXEL Wizard로 미리 ID를 1~5로 나눠서 세팅해둘 것)
  - LOAD_LEVEL: 지금 어떤 하중 레벨(L0/L1/L2/L3)로 구동 중인지 표시용 태그.
    실험 스케줄(Week1=L1, Week2=L2, Week3=L3)에 맞춰 실행할 때마다 바꿔줄 것.
"""

import csv
import os
import signal
import sys
import time
from datetime import datetime, timezone

from dynamixel_sdk import (
    PortHandler,
    PacketHandler,
    COMM_SUCCESS,
)

# ---------------------------------------------------------------------------
# 설정 (실물 서보 도착 후 여기만 맞추면 됨)
# ---------------------------------------------------------------------------

PORT = "/dev/ttyUSB0"          # U2D2 포트. 실제 연결 후 확인해서 수정.
BAUDRATE = 57600               # XL430 기본 baudrate
PROTOCOL_VERSION = 2.0         # X 시리즈는 Protocol 2.0

SERVO_IDS = [1, 2, 3, 4, 5]    # 데이지체인에 물린 서보 ID들. 실제 구성에 맞게 수정.

POLL_HZ = 1.0                  # 연속 로깅 폴링 주기 (Hz). 필요시 상향 가능.
LOG_DIR = "logs"
LOAD_LEVEL = "L0"              # 현재 실험 단계 태그: "L0"(베이스라인) / "L1" / "L2" / "L3"

# XL430 (Protocol 2.0, X 시리즈 공통) Control Table 주소
# 실제 값은 서보 도착 후 이메뉴얼(emanual.robotis.com)에서 재확인 권장
ADDR_TORQUE_ENABLE = 64
ADDR_GOAL_POSITION = 116
ADDR_PRESENT_POSITION = 132
ADDR_PRESENT_VELOCITY = 128
ADDR_PRESENT_CURRENT = 126     # X 시리즈: Present Current (mA 단위, 2 byte, signed)
ADDR_PRESENT_TEMPERATURE = 146  # 1 byte, 섭씨

LEN_PRESENT_POSITION = 4
LEN_PRESENT_CURRENT = 2
LEN_PRESENT_TEMPERATURE = 1

# ---------------------------------------------------------------------------


class DynamixelLogger:
    def __init__(self, port, baudrate, protocol_version, servo_ids):
        self.port_handler = PortHandler(port)
        self.packet_handler = PacketHandler(protocol_version)
        self.servo_ids = servo_ids
        self._running = True

        if not self.port_handler.openPort():
            raise RuntimeError(f"포트 {port} 열기 실패 — U2D2 연결/포트명 확인 필요")
        if not self.port_handler.setBaudRate(baudrate):
            raise RuntimeError(f"baudrate {baudrate} 설정 실패")

        print(f"[OK] 포트 {port} 연결됨, baudrate={baudrate}")

    def read_present_position(self, servo_id):
        pos, result, error = self.packet_handler.read4ByteTxRx(
            self.port_handler, servo_id, ADDR_PRESENT_POSITION
        )
        if result != COMM_SUCCESS:
            return None
        # 4바이트 unsigned로 읽히므로 필요시 signed 변환
        if pos > 0x7FFFFFFF:
            pos -= 0x100000000
        return pos

    def read_present_current(self, servo_id):
        cur, result, error = self.packet_handler.read2ByteTxRx(
            self.port_handler, servo_id, ADDR_PRESENT_CURRENT
        )
        if result != COMM_SUCCESS:
            return None
        if cur > 0x7FFF:
            cur -= 0x10000
        return cur  # mA 단위 (모델별 실제 scale은 컨트롤 테이블 참고)

    def read_present_temperature(self, servo_id):
        temp, result, error = self.packet_handler.read1ByteTxRx(
            self.port_handler, servo_id, ADDR_PRESENT_TEMPERATURE
        )
        if result != COMM_SUCCESS:
            return None
        return temp  # 섭씨

    def read_goal_position(self, servo_id):
        goal, result, error = self.packet_handler.read4ByteTxRx(
            self.port_handler, servo_id, ADDR_GOAL_POSITION
        )
        if result != COMM_SUCCESS:
            return None
        return goal

    def poll_all(self):
        """모든 서보에서 한 번씩 값을 읽어 리스트로 반환"""
        rows = []
        ts = datetime.now(timezone.utc).isoformat()
        for sid in self.servo_ids:
            pos = self.read_present_position(sid)
            goal = self.read_goal_position(sid)
            cur = self.read_present_current(sid)
            temp = self.read_present_temperature(sid)
            position_error = None
            if pos is not None and goal is not None:
                position_error = goal - pos
            rows.append(
                {
                    "timestamp_utc": ts,
                    "servo_id": sid,
                    "load_level": LOAD_LEVEL,
                    "goal_position": goal,
                    "present_position": pos,
                    "position_error": position_error,  # backlash의 실시간 proxy
                    "present_current_mA": cur,
                    "present_temperature_C": temp,
                }
            )
        return rows

    def close(self):
        self.port_handler.closePort()
        print("[OK] 포트 닫음")


def continuous_logging(logger: DynamixelLogger, poll_hz=POLL_HZ, log_dir=LOG_DIR):
    """
    연속 로깅 메인 루프. Ctrl+C로 안전하게 종료 가능.
    하루 단위로 파일을 나눠서 저장한다 (날짜 바뀌면 새 CSV 시작).
    """
    os.makedirs(log_dir, exist_ok=True)
    fieldnames = [
        "timestamp_utc",
        "servo_id",
        "load_level",
        "goal_position",
        "present_position",
        "position_error",
        "present_current_mA",
        "present_temperature_C",
    ]

    current_date = None
    csv_file = None
    writer = None
    interval = 1.0 / poll_hz

    def handle_sigint(sig, frame):
        print("\n[STOP] 종료 신호 수신, 안전하게 마무리 중...")
        if csv_file:
            csv_file.flush()
            csv_file.close()
        logger.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_sigint)

    print(f"[START] 연속 로깅 시작 (주기={interval:.2f}s, load_level={LOAD_LEVEL})")
    print("Ctrl+C로 안전하게 종료할 수 있습니다.")

    while True:
        today = datetime.now().strftime("%Y%m%d")
        if today != current_date:
            if csv_file:
                csv_file.close()
            current_date = today
            filepath = os.path.join(log_dir, f"dxl_log_{today}.csv")
            file_exists = os.path.exists(filepath)
            csv_file = open(filepath, "a", newline="")
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            print(f"[LOG] 오늘자 로그 파일: {filepath}")

        rows = logger.poll_all()
        for row in rows:
            writer.writerow(row)
        csv_file.flush()  # 중간에 꺼져도 데이터 보존되도록 즉시 flush

        time.sleep(interval)


def manual_backlash_check(logger: DynamixelLogger, servo_id, step_size=5, log_dir=LOG_DIR):
    """
    수동 정밀 backlash 측정. 하루 1회 정도 별도로 실행.

    방법: 현재 위치에서 목표 위치를 아주 조금씩(step_size 단위) 반대 방향으로
    움직이면서, present_position이 실제로 반응하기 시작하는 지점까지의
    goal-position 이동량을 측정한다. 이 이동량이 backlash(유격)의 근사치.

    주의: 이 함수는 실제로 서보를 움직이므로, 실행 전 주변 안전 확인 필요.
    """
    os.makedirs(log_dir, exist_ok=True)
    result_path = os.path.join(log_dir, "backlash_manual_log.csv")
    file_exists = os.path.exists(result_path)

    current_pos = logger.read_present_position(servo_id)
    if current_pos is None:
        print(f"[ERROR] servo {servo_id} 포지션 읽기 실패")
        return

    print(f"[BACKLASH CHECK] servo {servo_id}, 시작 위치={current_pos}")
    print("주의: 실제로 서보가 조금씩 움직입니다. 안전 확인 후 Enter를 누르세요.")
    input()

    # NOTE: 실제 goal position 쓰기(write4ByteTxRx)는 여기서는 생략.
    # 실물 도착 후 이 부분에 goal position 명령 + present_position 반응 감지
    # 로직을 추가해서 dead-zone 폭을 측정하는 코드로 채워 넣을 것.
    # (torque enable 상태, 안전 속도 제한 설정을 먼저 해두는 것을 권장)

    print("[TODO] goal position 미세 이동 + dead-zone 측정 로직은 실물 테스트 시 보완 필요")

    with open(result_path, "a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["timestamp_utc", "servo_id", "load_level", "start_position", "notes"],
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "servo_id": servo_id,
                "load_level": LOAD_LEVEL,
                "start_position": current_pos,
                "notes": "placeholder - 실물 테스트 후 실제 backlash 값으로 대체",
            }
        )
    print(f"[OK] 결과가 {result_path} 에 기록됨")


if __name__ == "__main__":
    logger = DynamixelLogger(PORT, BAUDRATE, PROTOCOL_VERSION, SERVO_IDS)
    try:
        # 평소엔 연속 로깅 실행
        continuous_logging(logger, poll_hz=POLL_HZ)

        # 수동 backlash 체크가 필요할 때는 위 continuous_logging 대신
        # 아래처럼 개별 서보에 대해 호출:
        # manual_backlash_check(logger, servo_id=1)
    finally:
        logger.close()
