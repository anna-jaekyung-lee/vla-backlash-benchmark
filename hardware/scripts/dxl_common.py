"""Shared helpers for DYNAMIXEL XL330-M288-T over U2D2 (Protocol 2.0).
pip install dynamixel-sdk
Port examples: Linux /dev/ttyUSB0, macOS /dev/tty.usbserial-XXXXXXXX, Windows COM3."""
import sys
from dynamixel_sdk import PortHandler, PacketHandler, COMM_SUCCESS

PROTOCOL = 2.0
# XL330 control table: name -> (address, size in bytes)
ADDR = {
    # EEPROM (write only with torque off)
    "id": (7, 1), "baud_rate": (8, 1), "return_delay_time": (9, 1), "drive_mode": (10, 1),
    "operating_mode": (11, 1), "current_limit": (38, 2), "velocity_limit": (44, 4),
    # RAM
    "torque_enable": (64, 1), "led": (65, 1), "hardware_error": (70, 1),
    "position_d_gain": (80, 2), "position_i_gain": (82, 2), "position_p_gain": (84, 2),
    "goal_current": (102, 2), "profile_acceleration": (108, 4), "profile_velocity": (112, 4),
    "goal_position": (116, 4), "present_current": (126, 2), "present_velocity": (128, 4),
    "present_position": (132, 4), "present_input_voltage": (144, 2), "present_temperature": (146, 1),
}
SIGNED = {"present_current", "goal_current", "present_velocity", "present_position", "goal_position"}
BAUD_CODES = {0: 9600, 1: 57600, 2: 115200, 3: 1_000_000, 4: 2_000_000, 5: 3_000_000, 6: 4_000_000}
OPERATING_MODES = {0: "current", 1: "velocity", 3: "position", 4: "extended position", 5: "current-based position", 16: "PWM"}
HW_ERROR_BITS = {0: "input voltage", 2: "overheating", 3: "motor encoder", 4: "electrical shock", 5: "overload"}
COUNTS_PER_REV = 4096          # 0.088 deg per count
VEL_UNIT_RPM = 0.229
CURRENT_UNIT_MA = 1.0


def open_port(port, baud):
    ph, pk = PortHandler(port), PacketHandler(PROTOCOL)
    if not ph.openPort():
        sys.exit(f"could not open {port} (check the cable, the port name, and that no other program has it)")
    if not ph.setBaudRate(baud):
        sys.exit(f"could not set baud {baud}")
    return ph, pk


def to_signed(val, size):
    bits = 8 * size
    return val - (1 << bits) if val >= 1 << (bits - 1) else val


def read(ph, pk, dxl_id, name):
    addr, size = ADDR[name]
    fn = {1: pk.read1ByteTxRx, 2: pk.read2ByteTxRx, 4: pk.read4ByteTxRx}[size]
    val, res, err = fn(ph, dxl_id, addr)
    if res != COMM_SUCCESS:
        raise IOError(pk.getTxRxResult(res))
    if name in SIGNED:
        val = to_signed(val, size)
    return val, err


def write(ph, pk, dxl_id, name, value):
    addr, size = ADDR[name]
    if value < 0:
        value += 1 << (8 * size)
    fn = {1: pk.write1ByteTxRx, 2: pk.write2ByteTxRx, 4: pk.write4ByteTxRx}[size]
    res, err = fn(ph, dxl_id, addr, value)
    return res, err


def decode_hw_error(byte):
    return [label for bit, label in HW_ERROR_BITS.items() if byte >> bit & 1] or ["none"]
