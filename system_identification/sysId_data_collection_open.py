#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════╗
║  RH56DFTP System Identification — Data Collection                  ║
║  Inspire Robots Dexterous Hand                                     ║
║                                                                    ║
║  Sends sinusoidal angle commands per-DOF at multiple frequencies,  ║
║  records commanded vs actual angles, forces, currents, and         ║
║  timestamps for actuator model fitting in Isaac Sim.               ║
╚══════════════════════════════════════════════════════════════════════╝

Protocol reference:
  - Modbus TCP  (default IP 192.168.11.210 : 6000)
  - RS485 fallback via pyserial  (115200 8N1)

Usage:
  pip install pymodbus numpy matplotlib

  # Modbus TCP (default)
  python rh56dftp_sysid_collect.py

  # RS485
  python rh56dftp_sysid_collect.py --transport rs485 --port /dev/ttyUSB0

  # Custom parameters
  python rh56dftp_sysid_collect.py --freqs 0.25 0.5 1.0 2.0 --duration 12 --output ./my_data
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import struct
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Register map  (byte addresses from the RH56DFTP User Manual V1.0.0)
# ---------------------------------------------------------------------------
# For Modbus TCP, register address = byte_address // 2
# Each register is 16-bit (1 short = 2 bytes)

REG = {
    # Writable
    "HAND_ID":              1000,
    "CLEAR_ERROR":          1004,
    "FORCE_SENSOR_CLB":     1009,
    "DEFAULT_SPEED_SET":    1032,   # 6 shorts
    "DEFAULT_FORCE_SET":    1044,   # 6 shorts
    "POS_SET":              1474,   # 6 shorts  (actuator position 0-2000)
    "ANGLE_SET":            1486,   # 6 shorts  (angle 0-1000, -1 = no action)
    "FORCE_SET":            1498,   # 6 shorts  (force threshold 0-3000, unit: grams)
    "SPEED_SET":            1522,   # 6 shorts  (speed 0-1000)

    # Read-only
    "POS_ACT":              1534,   # 6 shorts
    "ANGLE_ACT":            1546,   # 6 shorts
    "FORCE_ACT":            1582,   # 6 shorts  (signed, grams)
    "CURRENT":              1594,   # 6 shorts  (mA)
    "ERROR":                1606,   # 6 bytes
    "TEMP":                 1618,   # 6 bytes
}

DOF_NAMES = [
    "little_finger",    # DOF 0
    "ring_finger",      # DOF 1
    "middle_finger",    # DOF 2
    "index_finger",     # DOF 3
    "thumb_bend",       # DOF 4
    "thumb_rotation",   # DOF 5
]

NUM_DOFS = 6

# Angle convention (confirmed on hardware):
#   0    = fully CLOSED (fingers bent)
#   1000 = fully OPEN   (fingers straight)
ANGLE_OPEN   = 1000
ANGLE_CLOSED = 0

# Angle units are abstract 0-1000.  Physical degrees per DOF:
#   Fingers 0-3 :  20° (open, val=0) → 176° (closed, val=1000)
#   Thumb bend  : -13° (open, val=0) →  70° (closed, val=1000)
#   Thumb rot   :  90° (val=0)       → 165° (val=1000)


# ---------------------------------------------------------------------------
# Transport layer — Modbus TCP or RS485
# ---------------------------------------------------------------------------

class ModbusTCPTransport:
    """Communicate with the hand over Modbus TCP (Ethernet)."""

    def __init__(self, ip: str = "192.168.11.210", port: int = 6000,
                 unit_id: int = 0xFF, addr_halve: bool = False):
        from pymodbus.client import ModbusTcpClient
        self.client = ModbusTcpClient(ip, port=port, timeout=2)
        self.unit_id = unit_id
        self.addr_halve = addr_halve
        if not self.client.connect():
            raise ConnectionError(f"Cannot connect to {ip}:{port}")
        mode = "byte_addr // 2" if addr_halve else "direct"
        print(f"[OK] Connected via Modbus TCP → {ip}:{port}  "
              f"(unit=0x{unit_id:02X}, addr={mode})")

    def _reg_addr(self, byte_addr: int) -> int:
        return byte_addr // 2 if self.addr_halve else byte_addr

    def read_registers(self, byte_addr: int, count: int) -> list[int]:
        """Read `count` holding registers starting at byte_addr."""
        reg_addr = self._reg_addr(byte_addr)
        result = self.client.read_holding_registers(reg_addr, count, slave=self.unit_id)
        if result.isError():
            raise IOError(f"Modbus read error at reg {reg_addr}: {result}")
        return list(result.registers)

    def write_registers(self, byte_addr: int, values: list[int]):
        """Write multiple holding registers."""
        reg_addr = self._reg_addr(byte_addr)
        # Convert signed int16 values to unsigned for Modbus
        unsigned = [v & 0xFFFF for v in values]
        result = self.client.write_registers(reg_addr, unsigned, slave=self.unit_id)
        if result.isError():
            raise IOError(f"Modbus write error at reg {reg_addr}: {result}")

    def write_single_register(self, byte_addr: int, value: int):
        """Write a single holding register."""
        reg_addr = self._reg_addr(byte_addr)
        result = self.client.write_register(reg_addr, value & 0xFFFF, slave=self.unit_id)
        if result.isError():
            raise IOError(f"Modbus write error at reg {reg_addr}: {result}")

    def close(self):
        self.client.close()


class RS485Transport:
    """
    Communicate with the hand over RS485 using the proprietary
    packet protocol from the user manual (0xEB 0x90 framing).
    """

    HEADER_TX = bytes([0xEB, 0x90])
    HEADER_RX = bytes([0x90, 0xEB])

    def __init__(self, port: str = "/dev/ttyUSB0", baudrate: int = 115200, hand_id: int = 1):
        import serial
        self.ser = serial.Serial(port, baudrate=baudrate, bytesize=8,
                                 parity="N", stopbits=1, timeout=0.5)
        self.hand_id = hand_id
        print(f"[OK] Connected via RS485 → {port} @ {baudrate}")

    def _checksum(self, data: bytes) -> int:
        return sum(data) & 0xFF

    def read_registers(self, byte_addr: int, count: int) -> list[int]:
        """
        Read register group.  `count` is the number of 16-bit registers.
        Returns a list of signed int16 values.
        """
        reg_len = count * 2  # bytes to read
        addr_l = byte_addr & 0xFF
        addr_h = (byte_addr >> 8) & 0xFF
        payload = bytes([self.hand_id, 0x04, 0x11, addr_l, addr_h, reg_len])
        chk = self._checksum(payload)
        frame = self.HEADER_TX + payload + bytes([chk])
        self.ser.reset_input_buffer()
        self.ser.write(frame)

        # Read response: header(2) + hand_id(1) + data_len(1) + 0x11(1) + addr(2) + data + chk(1)
        resp_header = self.ser.read(7)  # up to and including addr_h
        if len(resp_header) < 7:
            raise IOError("RS485 read timeout")
        data_len = resp_header[3] - 3  # subtract opcode + addr bytes
        data_bytes = self.ser.read(data_len + 1)  # data + checksum
        if len(data_bytes) < data_len + 1:
            raise IOError("RS485 incomplete response")

        # Parse little-endian int16 values
        values = []
        for i in range(0, data_len, 2):
            val = struct.unpack_from("<h", data_bytes, i)[0]
            values.append(val)
        return values

    def write_registers(self, byte_addr: int, values: list[int]):
        """Write a group of 16-bit signed values."""
        reg_len = len(values) * 2
        addr_l = byte_addr & 0xFF
        addr_h = (byte_addr >> 8) & 0xFF
        data = b""
        for v in values:
            data += struct.pack("<h", int(v))
        frame_data_len = reg_len + 3
        payload = bytes([self.hand_id, frame_data_len, 0x12, addr_l, addr_h]) + data
        chk = self._checksum(payload)
        frame = self.HEADER_TX + payload + bytes([chk])
        self.ser.reset_input_buffer()
        self.ser.write(frame)

        # Read ack
        ack = self.ser.read(9)
        if len(ack) < 9:
            raise IOError("RS485 write ack timeout")

    def write_single_register(self, byte_addr: int, value: int):
        self.write_registers(byte_addr, [value])

    def close(self):
        self.ser.close()


# ---------------------------------------------------------------------------
# High-level hand interface
# ---------------------------------------------------------------------------

class RH56Hand:
    """High-level wrapper around the RH56DFTP registers."""

    def __init__(self, transport):
        self.tr = transport

    # --- Reads ---

    def read_angles(self) -> list[int]:
        """Read actual angles for all 6 DOFs (0-1000)."""
        return self.tr.read_registers(REG["ANGLE_ACT"], NUM_DOFS)

    def read_positions(self) -> list[int]:
        """Read actual actuator positions for all 6 DOFs (0-2000)."""
        return self.tr.read_registers(REG["POS_ACT"], NUM_DOFS)

    def read_forces(self) -> list[int]:
        """Read actual forces for all 6 DOFs (signed, grams)."""
        return self.tr.read_registers(REG["FORCE_ACT"], NUM_DOFS)

    def read_currents(self) -> list[int]:
        """Read actuator currents for all 6 DOFs (mA)."""
        return self.tr.read_registers(REG["CURRENT"], NUM_DOFS)

    def read_errors(self) -> list[int]:
        """Read error codes for all 6 DOFs."""
        # 6 bytes → 3 registers (each reg = 2 bytes)
        regs = self.tr.read_registers(REG["ERROR"], 3)
        errors = []
        for r in regs:
            errors.append(r & 0xFF)
            errors.append((r >> 8) & 0xFF)
        return errors[:NUM_DOFS]

    def read_temps(self) -> list[int]:
        """Read actuator temperatures (°C)."""
        regs = self.tr.read_registers(REG["TEMP"], 3)
        temps = []
        for r in regs:
            temps.append(r & 0xFF)
            temps.append((r >> 8) & 0xFF)
        return temps[:NUM_DOFS]

    def read_full_state(self) -> dict:
        """Read all sensor data in one batch for maximum temporal coherence."""
        angles = self.read_angles()
        positions = self.read_positions()
        forces = self.read_forces()
        currents = self.read_currents()
        return {
            "angle_act": angles,
            "pos_act": positions,
            "force_act": forces,
            "current_act": currents,
        }

    # --- Writes ---

    def set_angles(self, angles: list[int]):
        """Set target angles for all 6 DOFs.  Use -1 for 'no action'."""
        assert len(angles) == NUM_DOFS
        self.tr.write_registers(REG["ANGLE_SET"], angles)

    def set_single_angle(self, dof: int, value: int):
        """Set angle for a single DOF.  Others get -1 (no action)."""
        cmd = [-1] * NUM_DOFS
        cmd[dof] = value
        self.set_angles(cmd)

    def set_speeds(self, speeds: list[int]):
        """Set speed for all 6 DOFs (0-1000).  1000 ≈ 600ms full stroke."""
        assert len(speeds) == NUM_DOFS
        self.tr.write_registers(REG["SPEED_SET"], speeds)

    def set_force_thresholds(self, forces: list[int]):
        """Set force control thresholds (0-3000, grams)."""
        assert len(forces) == NUM_DOFS
        self.tr.write_registers(REG["FORCE_SET"], forces)

    def clear_errors(self):
        self.tr.write_single_register(REG["CLEAR_ERROR"], 1)

    def open_all(self):
        """Fully open all fingers (angle=ANGLE_OPEN=1000)."""
        self.set_angles([ANGLE_OPEN] * NUM_DOFS)

    def close(self):
        self.tr.close()


# ---------------------------------------------------------------------------
# Sinusoidal trajectory generation
# ---------------------------------------------------------------------------

@dataclass
class SweepConfig:
    """Parameters for one sinusoidal sweep on one DOF."""
    dof:           int
    frequency_hz:  float
    duration_s:    float
    center:        int = 500      # center of oscillation (hand units 0-1000)
    amplitude:     int = 300      # half-range in hand units
    speed:         int = 1000     # hand speed register (max)
    force_limit:   int = 1500     # grams — moderate to avoid damage

    @property
    def angle_min(self) -> int:
        return max(0, self.center - self.amplitude)

    @property
    def angle_max(self) -> int:
        return min(1000, self.center + self.amplitude)


# Per-DOF safe defaults  (center, amplitude)
# Chosen conservatively to avoid mechanical limits
DOF_DEFAULTS = {
    0: (500, 300),   # little finger   → sweeps 200 (mostly closed) ↔ 800 (mostly open)
    1: (500, 300),   # ring finger
    2: (500, 300),   # middle finger
    3: (500, 300),   # index finger
    4: (500, 300),   # thumb bend
    5: (500, 300),   # thumb rotation
}


def generate_angle_command(t: float, cfg: SweepConfig) -> int:
    """Compute the sinusoidal angle command at time `t`."""
    raw = cfg.center + cfg.amplitude * (-np.cos(2 * np.pi * cfg.frequency_hz * t))
    return int(np.clip(round(raw), 0, 1000))


# ---------------------------------------------------------------------------
# Data recording
# ---------------------------------------------------------------------------

@dataclass
class Sample:
    t:              float     # wall-clock time (seconds from sweep start)
    t_abs:          float     # absolute timestamp (time.time())
    dof:            int       # DOF index being excited
    freq_hz:        float     # commanded frequency
    cmd_angle:      int       # commanded angle (hand units)
    act_angles:     list      # actual angles  (all 6 DOFs)
    act_positions:  list      # actual actuator positions (all 6 DOFs)
    act_forces:     list      # actual forces (all 6 DOFs, grams)
    act_currents:   list      # actual currents (all 6 DOFs, mA)


def run_sweep(hand: RH56Hand, cfg: SweepConfig, sample_rate_target: float = 100.0
              ) -> list[Sample]:
    """
    Execute one sinusoidal sweep and record data.

    Parameters
    ----------
    hand : RH56Hand
    cfg  : SweepConfig
    sample_rate_target : float
        Target sampling rate in Hz. Actual rate depends on comms latency.

    Returns
    -------
    list of Sample
    """
    dt_target = 1.0 / sample_rate_target
    samples: list[Sample] = []

    dof_name = DOF_NAMES[cfg.dof]
    print(f"\n  ▸ DOF {cfg.dof} ({dof_name})  |  freq={cfg.frequency_hz:.2f} Hz  "
          f"|  center={cfg.center}  amp={cfg.amplitude}  dur={cfg.duration_s}s")

    # Pre-position: open all fingers, then move target DOF to start
    start_angle = generate_angle_command(0.0, cfg)
    cmd_all = [ANGLE_OPEN] * NUM_DOFS   # all fingers open
    cmd_all[cfg.dof] = start_angle      # except the one we're testing
    hand.set_angles(cmd_all)
    time.sleep(1.0)  # allow settling

    t0 = time.time()
    t_elapsed = 0.0
    n = 0

    try:
        while t_elapsed < cfg.duration_s:
            loop_start = time.time()
            t_elapsed = loop_start - t0

            # Command: active DOF follows sinusoid, all others held open
            cmd = generate_angle_command(t_elapsed, cfg)
            cmd_all = [ANGLE_OPEN] * NUM_DOFS
            cmd_all[cfg.dof] = cmd
            hand.set_angles(cmd_all)

            # Read state
            state = hand.read_full_state()

            sample = Sample(
                t=t_elapsed,
                t_abs=loop_start,
                dof=cfg.dof,
                freq_hz=cfg.frequency_hz,
                cmd_angle=cmd,
                act_angles=state["angle_act"],
                act_positions=state["pos_act"],
                act_forces=state["force_act"],
                act_currents=state["current_act"],
            )
            samples.append(sample)
            n += 1

            # Pace to target sample rate
            elapsed_loop = time.time() - loop_start
            sleep_time = dt_target - elapsed_loop
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\n  ⚠  Sweep interrupted by user")

    actual_rate = n / max(t_elapsed, 1e-6)
    print(f"    ✓ {n} samples  |  effective rate ≈ {actual_rate:.1f} Hz")
    return samples


# ---------------------------------------------------------------------------
# Rest period between sweeps
# ---------------------------------------------------------------------------

def open_and_verify(hand: RH56Hand, timeout_s: float = 3.0, tolerance: int = 50):
    """
    Open ALL fingers and verify they actually reached the open position.
    Open = ANGLE_OPEN (1000).  Checks that all DOFs are within `tolerance`
    of ANGLE_OPEN.  This prevents collisions between fingers (e.g. index
    vs thumb) when the next sweep begins.

    Returns True if all fingers verified open, False if timeout.
    """
    hand.open_all()
    t0 = time.time()
    while (time.time() - t0) < timeout_s:
        time.sleep(0.3)
        angles = hand.read_angles()
        if all(a >= (ANGLE_OPEN - tolerance) for a in angles):
            return True
        # Retry open command in case it was lost
        hand.open_all()

    # Timeout — report which fingers didn't open
    angles = hand.read_angles()
    for i in range(NUM_DOFS):
        if angles[i] < (ANGLE_OPEN - tolerance):
            print(f"  ⚠  DOF {i} ({DOF_NAMES[i]}) at angle={angles[i]}, "
                  f"expected ≥{ANGLE_OPEN - tolerance}")
    return False


def rest_and_check(hand: RH56Hand, pause_s: float = 2.0):
    """Open the hand, verify, and let actuators cool between sweeps."""
    print("    ↻ Opening all fingers...", end=" ", flush=True)
    ok = open_and_verify(hand)
    if ok:
        print("✓ verified open")
    else:
        print("⚠ some fingers may not be fully open — check visually!")

    time.sleep(pause_s)

    errors = hand.read_errors()
    temps = hand.read_temps()
    for i in range(NUM_DOFS):
        if errors[i] != 0:
            print(f"  ⚠  DOF {i} ({DOF_NAMES[i]}) error code: 0x{errors[i]:02X}")
            hand.clear_errors()
            time.sleep(0.5)
        if temps[i] > 55:
            print(f"  ⚠  DOF {i} ({DOF_NAMES[i]}) temp={temps[i]}°C — pausing 10s to cool")
            time.sleep(10)


# ---------------------------------------------------------------------------
# Data export
# ---------------------------------------------------------------------------

def save_sweep_csv(samples: list[Sample], filepath: Path):
    """Save samples to a flat CSV file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        header = [
            "t", "t_abs", "dof", "freq_hz", "cmd_angle",
        ]
        for i in range(NUM_DOFS):
            header.append(f"angle_act_{i}")
        for i in range(NUM_DOFS):
            header.append(f"pos_act_{i}")
        for i in range(NUM_DOFS):
            header.append(f"force_act_{i}")
        for i in range(NUM_DOFS):
            header.append(f"current_act_{i}")
        writer.writerow(header)

        for s in samples:
            row = [
                f"{s.t:.6f}",
                f"{s.t_abs:.6f}",
                s.dof,
                f"{s.freq_hz:.3f}",
                s.cmd_angle,
            ]
            row.extend(s.act_angles)
            row.extend(s.act_positions)
            row.extend(s.act_forces)
            row.extend(s.act_currents)
            writer.writerow(row)


def save_sweep_npz(samples: list[Sample], filepath: Path):
    """Save samples as a compressed numpy archive for fast loading."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    n = len(samples)
    t         = np.array([s.t for s in samples], dtype=np.float64)
    t_abs     = np.array([s.t_abs for s in samples], dtype=np.float64)
    cmd_angle = np.array([s.cmd_angle for s in samples], dtype=np.int16)
    angles    = np.array([s.act_angles for s in samples], dtype=np.int16)
    positions = np.array([s.act_positions for s in samples], dtype=np.int16)
    forces    = np.array([s.act_forces for s in samples], dtype=np.int16)
    currents  = np.array([s.act_currents for s in samples], dtype=np.int16)

    np.savez_compressed(
        filepath,
        t=t, t_abs=t_abs, cmd_angle=cmd_angle,
        angle_act=angles, pos_act=positions,
        force_act=forces, current_act=currents,
        dof=samples[0].dof,
        freq_hz=samples[0].freq_hz,
    )


def generate_plots(output_dir: Path, all_samples: dict):
    """
    Generate per-DOF overview plots.

    all_samples: dict[(dof, freq)] → list[Sample]
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [skip] matplotlib not installed — no plots generated")
        return

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Group by DOF
    dofs_present = sorted(set(k[0] for k in all_samples))
    for dof in dofs_present:
        freqs = sorted(f for (d, f) in all_samples if d == dof)
        n_freq = len(freqs)

        fig, axes = plt.subplots(n_freq, 3, figsize=(18, 4 * n_freq),
                                  squeeze=False, constrained_layout=True)
        fig.suptitle(f"DOF {dof} — {DOF_NAMES[dof]}", fontsize=14, fontweight="bold")

        for row, freq in enumerate(freqs):
            samples = all_samples[(dof, freq)]
            t = np.array([s.t for s in samples])
            cmd = np.array([s.cmd_angle for s in samples])
            act = np.array([s.act_angles[dof] for s in samples])
            force = np.array([s.act_forces[dof] for s in samples])
            current = np.array([s.act_currents[dof] for s in samples])

            # -- Angle tracking --
            ax = axes[row, 0]
            ax.plot(t, cmd, "b-", linewidth=0.8, label="commanded")
            ax.plot(t, act, "r-", linewidth=0.8, label="actual")
            ax.set_ylabel("Angle (units)")
            ax.set_title(f"freq = {freq:.2f} Hz")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

            # -- Tracking error --
            ax = axes[row, 1]
            ax.plot(t, cmd - act, "k-", linewidth=0.6)
            ax.set_ylabel("Error (cmd − act)")
            ax.set_title("Tracking error")
            ax.axhline(0, color="gray", linestyle="--", linewidth=0.5)
            ax.grid(True, alpha=0.3)

            # -- Force & current --
            ax = axes[row, 2]
            ax.plot(t, force, "g-", linewidth=0.6, label="force (g)")
            ax2 = ax.twinx()
            ax2.plot(t, current, "m-", linewidth=0.6, label="current (mA)")
            ax.set_ylabel("Force (g)", color="g")
            ax2.set_ylabel("Current (mA)", color="m")
            ax.set_title("Force & Current")
            ax.grid(True, alpha=0.3)

        for ax in axes[-1]:
            ax.set_xlabel("Time (s)")

        fpath = plot_dir / f"dof{dof}_{DOF_NAMES[dof]}.png"
        fig.savefig(fpath, dpi=150)
        plt.close(fig)
        print(f"  📊 {fpath}")


# ---------------------------------------------------------------------------
# Experiment metadata
# ---------------------------------------------------------------------------

def save_metadata(output_dir: Path, args, sweep_configs: list[SweepConfig]):
    """Save a JSON manifest of the full experiment."""
    meta = {
        "hand_model": "Inspire Robots RH56DFTP",
        "transport": args.transport,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "frequencies_hz": args.freqs,
        "duration_per_sweep_s": args.duration,
        "sample_rate_target_hz": args.rate,
        "dofs_tested": args.dofs,
        "sweeps": [],
    }
    for cfg in sweep_configs:
        meta["sweeps"].append({
            "dof": cfg.dof,
            "dof_name": DOF_NAMES[cfg.dof],
            "frequency_hz": cfg.frequency_hz,
            "center": cfg.center,
            "amplitude": cfg.amplitude,
            "speed": cfg.speed,
            "force_limit": cfg.force_limit,
        })
    with open(output_dir / "experiment_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="RH56DFTP System Identification — Sinusoidal Data Collection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Default: Modbus TCP, all DOFs, 3 frequencies
  python rh56dftp_sysid_collect.py

  # RS485, only thumb DOFs, custom frequencies
  python rh56dftp_sysid_collect.py \\
      --transport rs485 --port /dev/ttyUSB0 \\
      --dofs 4 5 --freqs 0.25 0.5 1.0 2.0 3.0

  # Dry run (no hardware — generates fake data for testing)
  python rh56dftp_sysid_collect.py --dry-run
        """,
    )

    # Transport
    p.add_argument("--transport", choices=["tcp", "rs485"], default="tcp",
                   help="Communication transport (default: tcp)")
    p.add_argument("--ip", default="192.168.11.210",
                   help="Modbus TCP IP address (default: 192.168.11.210)")
    p.add_argument("--tcp-port", type=int, default=6000,
                   help="Modbus TCP port (default: 6000)")
    p.add_argument("--port", default="/dev/ttyUSB0",
                   help="RS485 serial port (default: /dev/ttyUSB0)")
    p.add_argument("--baudrate", type=int, default=115200,
                   help="RS485 baud rate (default: 115200)")
    p.add_argument("--hand-id", type=int, default=0xFF,
                   help="Modbus unit ID (default: 0xFF as per RH56DFTP manual)")
    p.add_argument("--addr-halve", action="store_true",
                   help="Divide register addresses by 2 (try if direct fails)")

    # Sweep parameters
    p.add_argument("--dofs", type=int, nargs="+", default=list(range(NUM_DOFS)),
                   help="DOFs to sweep (default: 0 1 2 3 4 5)")
    p.add_argument("--freqs", type=float, nargs="+", default=[0.5, 1.0, 2.0],
                   help="Sinusoidal frequencies in Hz (default: 0.5 1.0 2.0)")
    p.add_argument("--duration", type=float, default=10.0,
                   help="Duration per sweep in seconds (default: 10)")
    p.add_argument("--rate", type=float, default=100.0,
                   help="Target sampling rate in Hz (default: 100)")
    p.add_argument("--center", type=int, default=None,
                   help="Override center angle for all DOFs (default: per-DOF)")
    p.add_argument("--amplitude", type=int, default=None,
                   help="Override amplitude for all DOFs (default: per-DOF)")
    p.add_argument("--speed", type=int, default=1000,
                   help="Hand speed register value 0-1000 (default: 1000 = max)")
    p.add_argument("--force-limit", type=int, default=1500,
                   help="Force threshold in grams (default: 1500)")

    # Output
    p.add_argument("--output", "-o", default="./sysid_data",
                   help="Output directory (default: ./sysid_data)")
    p.add_argument("--no-plots", action="store_true",
                   help="Skip plot generation")

    # Utility
    p.add_argument("--dry-run", action="store_true",
                   help="Simulate without hardware (for testing the script)")

    return p


class DryRunTransport:
    """Fake transport for testing the script without hardware."""

    def __init__(self):
        self._angles = [ANGLE_OPEN] * NUM_DOFS
        self._target = [ANGLE_OPEN] * NUM_DOFS
        self._t0 = time.time()
        print("[DRY RUN] No hardware — generating synthetic data")

    def read_registers(self, byte_addr: int, count: int) -> list[int]:
        # Simulate response lag + noise
        if byte_addr == REG["ANGLE_ACT"]:
            # Simulate first-order lag on each DOF
            for i in range(NUM_DOFS):
                alpha = 0.85  # lag factor
                noise = np.random.randint(-5, 6)
                self._angles[i] = int(alpha * self._angles[i]
                                      + (1 - alpha) * self._target[i] + noise)
                self._angles[i] = max(0, min(1000, self._angles[i]))
            return list(self._angles)
        elif byte_addr == REG["POS_ACT"]:
            return [a * 2 for a in self._angles]
        elif byte_addr == REG["FORCE_ACT"]:
            return [np.random.randint(-20, 20) for _ in range(count)]
        elif byte_addr == REG["CURRENT"]:
            return [max(0, abs(self._target[i] - self._angles[i]) * 2
                        + np.random.randint(0, 30)) for i in range(count)]
        elif byte_addr == REG["ERROR"]:
            return [0, 0, 0]
        elif byte_addr == REG["TEMP"]:
            return [35, 35, 35]
        return [0] * count

    def write_registers(self, byte_addr: int, values: list[int]):
        if byte_addr == REG["ANGLE_SET"]:
            for i, v in enumerate(values):
                if v >= 0:
                    self._target[i] = v

    def write_single_register(self, byte_addr: int, value: int):
        pass

    def close(self):
        pass


def main():
    parser = build_parser()
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ----- Connect -----
    if args.dry_run:
        transport = DryRunTransport()
    elif args.transport == "tcp":
        transport = ModbusTCPTransport(ip=args.ip, port=args.tcp_port,
                                       unit_id=args.hand_id,
                                       addr_halve=args.addr_halve)
    else:
        transport = RS485Transport(port=args.port, baudrate=args.baudrate,
                                    hand_id=args.hand_id)

    hand = RH56Hand(transport)

    # ----- Safety setup -----
    print("\n── Safety setup ──")
    hand.clear_errors()
    hand.set_speeds([args.speed] * NUM_DOFS)
    hand.set_force_thresholds([args.force_limit] * NUM_DOFS)
    print(f"  Speed:       {args.speed}")
    print(f"  Force limit: {args.force_limit} g")

    # Check initial state
    initial_angles = hand.read_angles()
    initial_temps = hand.read_temps()
    print(f"  Angles:      {initial_angles}")
    print(f"  Temps (°C):  {initial_temps}")

    # ----- Build sweep schedule -----
    sweep_configs: list[SweepConfig] = []
    for dof in args.dofs:
        c, a = DOF_DEFAULTS.get(dof, (500, 300))
        if args.center is not None:
            c = args.center
        if args.amplitude is not None:
            a = args.amplitude
        for freq in args.freqs:
            sweep_configs.append(SweepConfig(
                dof=dof,
                frequency_hz=freq,
                duration_s=args.duration,
                center=c,
                amplitude=a,
                speed=args.speed,
                force_limit=args.force_limit,
            ))

    total = len(sweep_configs)
    est_time = total * (args.duration + 3)  # sweep + rest
    print(f"\n── Experiment plan ──")
    print(f"  DOFs:        {args.dofs}")
    print(f"  Frequencies: {args.freqs} Hz")
    print(f"  Duration:    {args.duration}s per sweep")
    print(f"  Total:       {total} sweeps  ≈ {est_time/60:.1f} min")

    # ----- Pre-flight: hand MUST be open before we start -----
    # This is the LAST thing before ENTER — nothing else touches the hand after this.
    print(f"\n── Pre-flight: opening hand ──")

    if not args.dry_run:
        max_retries = 5
        hand_is_open = False
        OPEN_TOLERANCE = 100  # hand units from ANGLE_OPEN (1000)

        for attempt in range(1, max_retries + 1):
            hand.set_force_thresholds([3000] * NUM_DOFS)  # max force to push through resistance
            hand.set_angles([ANGLE_OPEN] * NUM_DOFS)       # 1000 = open
            print(f"  Attempt {attempt}/{max_retries}: sent ANGLE_SET = [{ANGLE_OPEN}] × 6")
            time.sleep(2.5)

            angles = hand.read_angles()
            print(f"  ANGLE_ACT = {angles}")

            stuck = []
            for i in range(NUM_DOFS):
                if angles[i] < (ANGLE_OPEN - OPEN_TOLERANCE):
                    stuck.append(f"DOF {i} ({DOF_NAMES[i]}) = {angles[i]}")

            if not stuck:
                print(f"  ✓ All fingers open!")
                hand_is_open = True
                break
            else:
                print(f"  ⚠ Not fully open:")
                for s in stuck:
                    print(f"      {s}")

        # Restore normal force threshold, re-send open to hold position
        hand.set_force_thresholds([args.force_limit] * NUM_DOFS)
        hand.set_angles([ANGLE_OPEN] * NUM_DOFS)

        if not hand_is_open:
            print(f"\n  ╔══════════════════════════════════════════════════╗")
            print(f"  ║  HAND DID NOT FULLY OPEN after {max_retries} attempts.      ║")
            print(f"  ║  Check physically:                               ║")
            print(f"  ║   - Is something blocking the fingers?           ║")
            print(f"  ║   - Is the 24V power supply connected?           ║")
            print(f"  ║   - Are there error codes? (run diag script)     ║")
            print(f"  ╚══════════════════════════════════════════════════╝")
            try:
                print(f"\n  Type 'force' to start anyway, or Ctrl+C to abort: ",
                      end="", flush=True)
                resp = input().strip().lower()
                if resp != "force":
                    print("  Aborted.")
                    hand.close()
                    return
            except KeyboardInterrupt:
                print("\n  Aborted.")
                hand.close()
                return

    else:
        # Dry run
        open_and_verify(hand)
        print("  ✓ (dry run)")

    # Nothing touches the hand between here and ENTER
    if not args.dry_run:
        try:
            print(f"\n  Hand is open. Press ENTER to start sweeps (Ctrl+C to abort)... ",
                  end="", flush=True)
            input()
        except KeyboardInterrupt:
            print("\nAborted.")
            hand.close()
            return

    # ----- Execute sweeps -----
    all_samples: dict[tuple[int, float], list[Sample]] = {}
    all_flat: list[Sample] = []

    for idx, cfg in enumerate(sweep_configs):
        print(f"\n{'='*60}")
        print(f"  Sweep {idx+1}/{total}")
        print(f"{'='*60}")

        # Ensure hand is open and healthy before each sweep
        rest_and_check(hand)

        # Set speed and force limit for this sweep
        hand.set_speeds([cfg.speed] * NUM_DOFS)
        hand.set_force_thresholds([cfg.force_limit] * NUM_DOFS)

        # Run the sweep
        samples = run_sweep(hand, cfg, sample_rate_target=args.rate)
        key = (cfg.dof, cfg.frequency_hz)
        all_samples[key] = samples
        all_flat.extend(samples)

        # Save individual sweep
        sweep_name = f"dof{cfg.dof}_{DOF_NAMES[cfg.dof]}_freq{cfg.frequency_hz:.2f}Hz"
        save_sweep_csv(samples, output_dir / "csv" / f"{sweep_name}.csv")
        save_sweep_npz(samples, output_dir / "npz" / f"{sweep_name}.npz")

    # ----- Final cleanup -----
    print(f"\n{'='*60}")
    print("  Sweeps complete — returning hand to open position")
    print(f"{'='*60}")
    open_and_verify(hand)
    time.sleep(1.0)

    # ----- Save combined data -----
    save_sweep_csv(all_flat, output_dir / "all_sweeps_combined.csv")
    save_metadata(output_dir, args, sweep_configs)

    # ----- Generate plots -----
    if not args.no_plots:
        print("\n── Generating plots ──")
        generate_plots(output_dir, all_samples)

    # ----- Summary -----
    print(f"\n╔{'═'*58}╗")
    print(f"║  Data collection complete!{' '*32}║")
    print(f"║  Output: {str(output_dir):<48} ║")
    print(f"║  Total samples: {len(all_flat):<41} ║")
    print(f"╚{'═'*58}╝")
    print(f"\nDirectory structure:")
    print(f"  {output_dir}/")
    print(f"  ├── experiment_metadata.json     (experiment config)")
    print(f"  ├── all_sweeps_combined.csv      (everything in one file)")
    print(f"  ├── csv/                          (per-sweep CSVs)")
    print(f"  ├── npz/                          (per-sweep numpy archives)")
    print(f"  └── plots/                        (angle tracking + error plots)")
    print(f"\nNext step: use this data to optimize actuator parameters")
    print(f"  (armature, stiffness, damping) in Isaac Sim.")

    hand.close()


if __name__ == "__main__":
    main()
