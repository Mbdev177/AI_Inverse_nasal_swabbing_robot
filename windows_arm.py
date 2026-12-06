"""Drive the ElRobot FOLLOWER directly from Windows (no Ubuntu, no Station).

    python windows_arm.py ports
    python windows_arm.py read    COM5
    python windows_arm.py play    COM5 poses_spot1.json
    python windows_arm.py save    COM5 poses_new.json    (releases torque)
Needs: python -m pip install pyserial
"""
import json
import sys
import time

# Calibrated ranges from Station on 2026-12-05. Update these if you recalibrate.
RANGES = {1: (1022, 3074), 2: (972, 3124), 3: (877, 3219), 4: (881, 3215),
          5: (131, 3965), 6: (1039, 3057), 7: (1158, 2938), 8: (1245, 2851)}
TORQUE, ACCEL, GOAL, SPEED, POSITION, VOLTAGE, STATUS = 0x28, 0x29, 0x2A, 0x2E, 0x38, 0x3E, 0x40


def packet(motor, command, data=b""):
    body = bytes([motor, len(data) + 2, command]) + data
    return b"\xff\xff" + body + bytes([~sum(body) & 0xFF])


class Arm:
    def __init__(self, port):
        self.port = port

    def read(self, motor, address, length):
        for _ in range(3):
            self.port.reset_input_buffer()
            self.port.write(packet(motor, 0x02, bytes([address, length])))
            reply = self.port.read(length + 6)
            if (len(reply) == length + 6 and reply[:3] == bytes([255, 255, motor])
                    and reply[-1] == (~sum(reply[2:-1]) & 0xFF)):
                return reply[5:-1]
        raise RuntimeError(f"No answer from motor {motor}. Check port, power and cables.")

    def write_all(self, address, values):
        """Write the same register on several motors at once."""
        size = len(next(iter(values.values())))
        data = bytes([address, size]) + b"".join(bytes([i]) + v for i, v in values.items())
        self.port.write(packet(0xFE, 0x83, data))
        self.port.flush()
        time.sleep(0.05)

    def position(self, motor):
        raw = int.from_bytes(self.read(motor, POSITION, 2), "little")
        return (4096 - (raw & 0x0FFF)) % 4096 if raw & 0x8000 else raw & 0x0FFF

    def positions(self):
        return {i: self.position(i) for i in RANGES}

    def goals(self, steps):
        self.write_all(GOAL, {i: s.to_bytes(2, "little") for i, s in steps.items()})

    def torque(self, on):
        self.write_all(TORQUE, {i: bytes([int(on)]) for i in RANGES})

    def check_follower(self):
        volts = {i: self.read(i, VOLTAGE, 1)[0] / 10 for i in RANGES}
        if min(volts.values()) < 9:
            sys.exit(f"Below 9 V {volts}: this is the leader, or 12 V power is off.")

    def hold(self):
        self.goals(self.positions())


def load(path):
    with open(path) as f:
        poses = json.load(f)
    problems = []
    for pose in poses:
        pose["joints"] = {int(i): s for i, s in pose["joints"].items()}
        if set(pose["joints"]) != set(RANGES):
            sys.exit(f"{pose['name']}: needs joints 1 to 8")
        for i, step in pose["joints"].items():
            lo, hi = RANGES[i]
            if not lo - 20 <= step <= hi + 20:
                problems.append(f"{pose['name']} joint {i} = {step}")
    if problems:
        sys.exit("Outside range:\n  " + "\n  ".join(problems))
    return poses


def move(arm, goal, timeout=10):
    command = dict(goal)
    arm.goals(command)
    end, previous, corrections = time.time() + timeout, None, 0
    while time.time() < end:
        time.sleep(0.4)
        now = arm.positions()
        errors = [i for i in RANGES if arm.read(i, STATUS, 1)[0]]
        if errors:
            arm.hold()
            sys.exit(f"Motors {errors} report an error. Stopped.")
        short = {i: goal[i] - now[i] for i in range(1, 8) if abs(goal[i] - now[i]) > 40}
        still = previous is not None and all(abs(now[i] - previous[i]) <= 3 for i in RANGES)
        if still and not short:
            # Jaws blocked by an object while closing: keep a gentle grip, not a hard stall.
            if now[8] - goal[8] > 60:
                arm.goals({8: now[8] - 60})
            return
        # Servos sag a little under load: aim slightly past a SMALL shortfall, twice at most.
        if still and corrections < 2 and all(abs(e) <= 100 for e in short.values()):
            for i, e in short.items():
                lo, hi = RANGES[i]
                command[i] = min(max(command[i] + e, lo), hi)
            arm.goals(command)
            corrections, previous = corrections + 1, None
            continue
        previous = now
    now = arm.positions()
    arm.hold()
    for i in range(1, 8):
        if abs(now[i] - goal[i]) > 40:
            print(f"  joint {i}: wanted {goal[i]}, stopped at {now[i]} "
                  f"({now[i] - goal[i]:+d} steps)")
    sys.exit("Did not arrive in time. Stopped and holding.")


def play(arm, path):
    poses = load(path)
    arm.check_follower()
    if input("Clear the area. Turn torque on? [y/N] ").lower() != "y":
        return
    arm.hold()  # so nothing jumps when torque turns on
    arm.write_all(SPEED, {i: (300).to_bytes(2, "little") for i in RANGES})
    arm.write_all(ACCEL, {i: bytes([20]) for i in RANGES})
    arm.torque(True)
    try:
        for pose in poses:
            if input(f"Move to '{pose['name']}'? [y/N] ").lower() != "y":
                break
            move(arm, pose["joints"])
        print("Torque stays on. The arm holds its position.")
    except KeyboardInterrupt:
        arm.hold()
        print("\nStopped and holding.")


def save(arm, path):
    arm.check_follower()
    if input("SUPPORT THE ARM: it can drop. Release torque? [y/N] ").lower() != "y":
        return
    arm.torque(False)
    poses = []
    while True:
        name = input("Position the arm by hand, type a name (empty to finish): ").strip()
        if not name:
            break
        joints = arm.positions()
        for i, step in joints.items():
            lo, hi = RANGES[i]
            if not lo <= step <= hi:
                print(f"  warning: joint {i} = {step} is outside {lo}..{hi}, redo this point")
                break
        else:
            poses.append({"name": name, "joints": joints})
            print("  saved")
    if poses:
        with open(path, "x") as f:  # never overwrites an existing file
            json.dump(poses, f, indent=2)
        print("Wrote", path)


def main():
    import serial
    from serial.tools import list_ports

    args = sys.argv[1:]
    if args == ["ports"]:
        for p in list_ports.comports():
            print(p.device, "-", p.description)
        return
    needed = {"read": 2, "play": 3, "save": 3}
    if not args or needed.get(args[0]) != len(args):
        sys.exit(__doc__)
    with serial.Serial(args[1], 1_000_000, timeout=0.1) as port:
        arm = Arm(port)
        if args[0] == "read":
            for i in RANGES:
                volts = arm.read(i, VOLTAGE, 1)[0] / 10
                print(f"joint {i}: step {arm.position(i):4d}  range {RANGES[i]}  {volts} V")
        elif args[0] == "play":
            play(arm, args[2])
        else:
            save(arm, args[2])


if __name__ == "__main__":
    main()
