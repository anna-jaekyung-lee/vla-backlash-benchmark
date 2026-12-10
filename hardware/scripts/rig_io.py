"""Rig I/O: the XL330 servo (via U2D2), the MT6835 encoder (via the Pico), and a simulated
rig with the same interface, so every script can be dry-run without hardware (--sim).

A rig object provides:
  now()            seconds (wall clock for the real rig, virtual for the simulation)
  command(deg)     goal position in degrees relative to the rig's home position
  read()           one synchronized sample (dict), servo first, then encoder
  wait_until(t)    sleep until t (real) or integrate the physics up to t (sim)
  status()         voltage, temperature, hardware error, encoder status
  close()          torque off, close ports
"""
import math
import time

import numpy as np

ENC_COUNTS = 1 << 21
SERVO_COUNTS = 4096
ENC_STATUS_BITS = {0: "over-speed", 1: "weak magnetic field", 2: "under-voltage"}


# ------------------------------------------------------------------ encoder
def crc8(data, init=0x00, poly=0x07):
    """CRC-8, polynomial x^8+x^2+x+1, MSB first (MT6835 datasheet). Init value is not given
    in the datasheet; 0x00 is assumed and checked against the alternative in encoder_check.py."""
    crc = init
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ poly) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def encode_burst(raw, status=0, crc_init=0x00):
    """Inverse of decode_burst: the 4 bytes the MT6835 returns for a 21-bit angle (used by the sim)."""
    b0, b1, b2 = (raw >> 13) & 0xFF, (raw >> 5) & 0xFF, ((raw & 0x1F) << 3) | (status & 0x07)
    return bytes([b0, b1, b2, crc8(bytes([b0, b1, b2]), crc_init)])


def decode_burst(b):
    """-> (21-bit angle, status bits, crc_ok). The datasheet does not give the CRC init value,
    so a frame passes if it matches with init 0x00 or 0xFF (encoder_check.py reports which)."""
    raw = (b[0] << 13) | (b[1] << 5) | (b[2] >> 3)
    ok = b[3] in (crc8(b[:3], 0x00), crc8(b[:3], 0xFF))
    return raw, b[2] & 0x07, int(ok)


def parse_encoder_line(line):
    """'aabbccdd 123456' from the Pico -> dict."""
    parts = line.strip().split()
    if not parts or len(parts[0]) != 8:
        raise ValueError(f"unexpected encoder reply: {line!r}")
    b = bytes.fromhex(parts[0])
    raw, status, crc_ok = decode_burst(b)
    return {"enc_raw": raw, "enc_deg": raw * 360.0 / ENC_COUNTS, "enc_status": status,
            "enc_crc_ok": crc_ok, "t_pico_us": int(parts[1]) if len(parts) > 1 else -1, "enc_bytes": parts[0]}


def describe_enc_status(status):
    return [v for k, v in ENC_STATUS_BITS.items() if status >> k & 1] or ["ok"]


class Encoder:
    def __init__(self, port, timeout=0.1):
        import serial
        self.ser = serial.Serial(port, 115200, timeout=timeout)
        time.sleep(0.3)
        self.ser.reset_input_buffer()
        self.ident = self.query(b"i")
        if "MT6835" not in self.ident:
            raise IOError(f"no MT6835 reader on {port} (got {self.ident!r}). Is main.py on the Pico, "
                          "and is no other program (Thonny) holding the port?")

    def query(self, cmd):
        self.ser.write(cmd)
        return self.ser.readline().decode(errors="replace").strip()

    def read(self):
        for _ in range(3):
            line = self.query(b"a")
            try:
                return parse_encoder_line(line)
            except ValueError:
                self.ser.reset_input_buffer()
        raise IOError("encoder: no valid reply from the Pico")

    def close(self):
        self.ser.close()


# ------------------------------------------------------------------ servo
class Servo:
    def __init__(self, port, dxl_id, baud=1_000_000):
        from dynamixel_sdk import GroupSyncRead, GroupSyncWrite, COMM_SUCCESS
        from dxl_common import open_port, read, write
        self._read, self._write, self.OK = read, write, COMM_SUCCESS
        self.ph, self.pk = open_port(port, baud)
        self.id = dxl_id
        _, res, _ = self.pk.ping(self.ph, dxl_id)
        if res != COMM_SUCCESS:
            raise IOError(f"servo ID {dxl_id} does not answer at {baud} baud (run dxl_scan.py)")
        self.sync_read = GroupSyncRead(self.ph, self.pk, 126, 10)   # current(2) velocity(4) position(4)
        self.sync_read.addParam(dxl_id)
        self.sync_write = GroupSyncWrite(self.ph, self.pk, 116, 4)   # goal position
        self._check_latency(port)

    @staticmethod
    def _check_latency(port):
        import os
        path = f"/sys/bus/usb-serial/devices/{os.path.basename(port)}/latency_timer"
        try:
            with open(path) as f:
                v = int(f.read())
            if v > 1:
                print(f"note: USB latency timer is {v} ms; for faster loops run:  echo 1 | sudo tee {path}")
        except OSError:
            pass

    def get(self, name):
        return self._read(self.ph, self.pk, self.id, name)[0]

    def set(self, name, value):
        self._write(self.ph, self.pk, self.id, name, value)

    def prepare(self):
        self.set("torque_enable", 0)
        mode = self.get("operating_mode")
        if mode != 4:
            raise IOError(f"servo is in operating mode {mode}; run dxl_configure.py first (needs mode 4)")
        self.set("profile_velocity", 0)        # we stream dense setpoints; no internal profile
        self.set("profile_acceleration", 0)
        self.set("torque_enable", 1)

    def gains(self):
        return {k: self.get(k) for k in ("position_p_gain", "position_i_gain", "position_d_gain")}

    def command_counts(self, counts):
        self.sync_write.clearParam()
        self.sync_write.addParam(self.id, list(int(counts).to_bytes(4, "little", signed=True)))
        self.sync_write.txPacket()

    def read_state(self):
        from dxl_common import to_signed
        res = self.sync_read.txRxPacket()
        if res != self.OK:
            raise IOError("servo sync read failed: " + self.pk.getTxRxResult(res))
        cur = to_signed(self.sync_read.getData(self.id, 126, 2), 2)
        vel = to_signed(self.sync_read.getData(self.id, 128, 4), 4)
        pos = to_signed(self.sync_read.getData(self.id, 132, 4), 4)
        return pos, vel, cur

    def close(self):
        try:
            self.set("torque_enable", 0)
        finally:
            self.ph.closePort()


class Rig:
    """Real hardware: servo + encoder. home_counts: servo position (counts) where a dog
    points at the collar's home mark (find_home.py)."""

    def __init__(self, servo_port, encoder_port, dxl_id, home_counts, baud=1_000_000):
        self.servo = Servo(servo_port, dxl_id, baud)
        self.enc = Encoder(encoder_port)
        self.home = int(home_counts)
        self.servo.prepare()

    def now(self):
        return time.perf_counter()

    def command(self, deg):
        self.servo.command_counts(self.home + round(deg * SERVO_COUNTS / 360.0))

    def read(self):
        t0 = time.perf_counter()
        pos, vel, cur = self.servo.read_state()
        t1 = time.perf_counter()
        e = self.enc.read()
        t2 = time.perf_counter()
        return {"t_host": t0, "dt_servo_ms": (t1 - t0) * 1e3, "dt_enc_ms": (t2 - t1) * 1e3,
                "servo_counts": pos, "servo_deg": (pos - self.home) * 360.0 / SERVO_COUNTS,
                "servo_vel_rpm": vel * 0.229, "servo_current_mA": cur * 1.0, **e}

    def wait_until(self, t):
        while True:
            dt = t - time.perf_counter()
            if dt <= 0:
                return
            time.sleep(dt - 0.0015 if dt > 0.002 else 0)

    def status(self):
        s = self.servo
        e = self.enc.read()
        return {"voltage_V": s.get("present_input_voltage") / 10.0, "temperature_C": s.get("present_temperature"),
                "hardware_error": s.get("hardware_error"), "enc_status": e["enc_status"],
                "enc_crc_ok": e["enc_crc_ok"], "servo_counts": s.get("present_position"), **s.gains()}

    def close(self):
        try:
            self.servo.close()
        finally:
            self.enc.close()


# ------------------------------------------------------------------ simulation
class SimRig:
    """Software stand-in for the rig: a stiff position-controlled servo drives a rotor through a
    dead zone of width gap_deg, with a spring-damper contact, rotor inertia and Coulomb friction.
    Readings are quantized like the real sensors and returned through the same encoder protocol."""

    def __init__(self, gap_deg=2.86, inertia=8.6e-5, coulomb=0.004, viscous=2e-5, k_contact=20.0,
                 zeta=0.2, servo_wn=60.0, enc_noise_deg=0.003, seed=0, home_counts=2048, start_deg=0.0):
        self.g = math.radians(gap_deg) / 2           # half gap, rad
        self.J, self.Tc, self.b, self.k = inertia, coulomb, viscous, k_contact
        self.c = 2 * zeta * math.sqrt(k_contact * inertia)
        self.wn = servo_wn
        self.rng = np.random.default_rng(seed)
        self.enc_noise = math.radians(enc_noise_deg)
        self.home = home_counts
        self.t = 0.0
        self.goal = math.radians(start_deg)
        self.qd = self.goal; self.wd = 0.0             # driver (servo output) angle / speed
        self.qr = self.goal - self.g; self.wr = 0.0    # rotor starts seated on the + flank
        self.tau = 0.0
        self.enc_offset = self.rng.uniform(0, 2 * math.pi)
        self.dt = 0.0005

    def now(self):
        return self.t

    def command(self, deg):
        self.goal = math.radians(deg)

    def _step(self, dt):
        # servo: critically damped 2nd-order tracking, speed-limited (XL330 ~10 rad/s at 5 V)
        a = self.wn ** 2 * (self.goal - self.qd) - 2 * self.wn * self.wd
        self.wd = max(-10.0, min(10.0, self.wd + a * dt))
        self.qd += self.wd * dt
        d, dd = self.qd - self.qr, self.wd - self.wr
        if d > self.g:
            tau = max(0.0, self.k * (d - self.g) + self.c * dd)
        elif d < -self.g:
            tau = min(0.0, self.k * (d + self.g) + self.c * dd)
        else:
            tau = 0.0
        self.tau = tau
        if abs(self.wr) < 1e-4 and abs(tau) <= self.Tc:
            self.wr = 0.0                               # stuck (static friction)
        else:
            fr = self.Tc * (1 if self.wr > 0 else -1 if self.wr < 0 else (1 if tau > 0 else -1))
            w_new = self.wr + (tau - fr - self.b * self.wr) / self.J * dt
            if self.wr != 0 and w_new * self.wr < 0:
                w_new = 0.0                             # friction stops it, does not reverse it
            self.wr = w_new
        self.qr += self.wr * dt

    def wait_until(self, t):
        while self.t < t - 1e-12:
            h = min(self.dt, t - self.t)
            self._step(h)
            self.t += h

    def read(self):
        counts = self.home + round(math.degrees(self.qd) * SERVO_COUNTS / 360.0)
        enc_angle = (self.qr + self.enc_offset + self.rng.normal(0, self.enc_noise)) % (2 * math.pi)
        raw = int(enc_angle / (2 * math.pi) * ENC_COUNTS) % ENC_COUNTS
        b = encode_burst(raw)
        e = parse_encoder_line(f"{b.hex()} {int(self.t * 1e6)}")
        cur = self.tau / 0.354 * 1000 + self.rng.normal(0, 8)   # XL330: ~0.35 N m/A at the output
        return {"t_host": self.t, "dt_servo_ms": 0.0, "dt_enc_ms": 0.0, "servo_counts": counts,
                "servo_deg": (counts - self.home) * 360.0 / SERVO_COUNTS,
                "servo_vel_rpm": self.wd * 60 / (2 * math.pi), "servo_current_mA": round(cur), **e}

    def status(self):
        return {"voltage_V": 5.0, "temperature_C": 30, "hardware_error": 0, "enc_status": 0, "enc_crc_ok": 1,
                "servo_counts": self.home, "position_p_gain": 400, "position_i_gain": 0, "position_d_gain": 0}

    def close(self):
        pass
