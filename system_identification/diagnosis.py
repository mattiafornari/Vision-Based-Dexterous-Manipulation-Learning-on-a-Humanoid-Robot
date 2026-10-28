#!/usr/bin/env python3
"""
RH56DFTP Modbus Diagnostic — trova l'indirizzamento corretto.

Prova 4 combinazioni:
  - unit_id = 1  vs  0xFF
  - address diretto  vs  address/2

Lancia con:
  python rh56dftp_diag.py --ip 192.168.123.210
"""

import argparse
from pymodbus.client import ModbusTcpClient

# ANGLE_ACT: byte address 1546 from the manual, 6 x int16
BYTE_ADDR = 1546
NUM_REGS = 6

def try_read(ip: str, port: int, unit_id: int, reg_addr: int, count: int) -> str:
    """Attempt a Modbus read and return a human-readable result."""
    client = ModbusTcpClient(ip, port=port, timeout=3)
    if not client.connect():
        return "CONNECTION FAILED"
    try:
        result = client.read_holding_registers(reg_addr, count, slave=unit_id)
        if result.isError():
            return f"ERROR: {result}"
        vals = list(result.registers)
        # Check if values look plausible (not all 0xFFFF, not all 0)
        all_ff = all(v == 0xFFFF for v in vals)
        all_zero = all(v == 0 for v in vals)
        in_range = all(0 <= v <= 1000 for v in vals)

        status = ""
        if all_ff:
            status = "  ✗ ALL 0xFFFF — wrong address or unit_id"
        elif in_range:
            status = "  ✓ VALUES IN RANGE 0-1000 — THIS ONE WORKS!"
        elif all_zero:
            status = "  ? all zeros — might be correct (hand just powered on)"
        else:
            status = "  ? unexpected values — check manually"

        return f"regs = {vals}{status}"
    except Exception as e:
        return f"EXCEPTION: {e}"
    finally:
        client.close()


def main():
    p = argparse.ArgumentParser(description="RH56DFTP Modbus addressing diagnostic")
    p.add_argument("--ip", default="192.168.123.210")
    p.add_argument("--port", type=int, default=6000)
    args = p.parse_args()

    addr_direct = BYTE_ADDR           # 1546
    addr_halved = BYTE_ADDR // 2      # 773

    combos = [
        ("unit=0xFF, addr=DIRECT (1546)", 0xFF, addr_direct),
        ("unit=0xFF, addr=HALVED (773)",  0xFF, addr_halved),
        ("unit=0x01, addr=DIRECT (1546)", 0x01, addr_direct),
        ("unit=0x01, addr=HALVED (773)",  0x01, addr_halved),
    ]

    print(f"╔══════════════════════════════════════════════════╗")
    print(f"║  RH56DFTP Modbus TCP Diagnostic                 ║")
    print(f"║  Target: {args.ip}:{args.port:<24}  ║")
    print(f"║  Reading ANGLE_ACT ({NUM_REGS} registers)             ║")
    print(f"╚══════════════════════════════════════════════════╝\n")

    for label, uid, addr in combos:
        print(f"  [{label}]")
        result = try_read(args.ip, args.port, uid, addr, NUM_REGS)
        print(f"    {result}\n")

    print("Copy the output above and the working combination is your answer.")
    print("Then run the main script with the correct --hand-id (1 or 255).")


if __name__ == "__main__":
    main()
