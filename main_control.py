"""Control program: camera 1 check -> arm to the nose -> distance gate -> end effector -> home.

    python main_control.py --dry-run --gap-max 150            (no arm connected: test the logic)
    python main_control.py --port COM13 --gap-max 150         (real arm)

One cycle (poses come from poses_spot1.json):
    1. IDLE      camera 1 sees swab_tip and nose_tip at their saved positions
    2. arm plays initial, above_tool, at_tool, grasp, lift, near_nose (each move confirmed)
    3. GATE      at near_nose: swab-to-nose gap inside the band, nose not moved, camera 2 ok.
                 Otherwise HOLD: the arm stays and the display says why.
    4. EFFECTOR  start signal to the end effector, the arm gets no commands until it is done
    5. arm plays home, then waits --wait seconds and checks again from the top

Display: one window for the 7-inch screen: camera 1 and camera 2 (--cam2-view 2) on top, the
message for the person below. Options: --screen 1024x600, --fullscreen, --display-x 1920 for an
extended screen. Keys (click the window first):
    r  save the current swab_tip / nose_tip positions as the reference (idle only)
    g  start a cycle when the status says READY
    y  confirm the next step (arm torque on, each move, end effector start)
    h  after a stop: move to the home pose
    x  stop: the arm holds, the end effector gets STOP
    q  quit (the arm keeps holding its position)

While the arm moves the window does not update and keys are not read. The emergency stop is the
arm's power switch: keep it in reach. Dummy head only.
"""
import argparse
import json
import math
import os
import sys
import threading
import time

import cv2
import numpy as np

from cam2_gate import make_cam2
from end_effector import make_end_effector

SWAB, NOSE = "swab_tip", "nose_tip"
TO_NOSE = ["initial", "above_tool", "at_tool", "grasp", "lift", "near_nose"]
AFTER = ["home"]
REFERENCE_FILE = "reference.json"
MAX_DISTANCE = 40     # pixels: how far swab/nose may be from their saved positions
STABLE_FRAMES = 10    # a check must pass this many frames in a row
MIN_CONFIDENCE = 0.6  # detections below this are ignored by the logic
GREEN, ORANGE, RED, WHITE = (0, 255, 0), (0, 165, 255), (0, 0, 255), (255, 255, 255)
YELLOW, GREY = (0, 255, 255), (140, 140, 140)
WINDOW = "demo"

now = time.monotonic


class ControlError(Exception):
    pass


class ArmError(ControlError):
    pass


# ---------------------------------------------------------------- hardware wrappers

class Camera:
    def __init__(self, index):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not self.cap.isOpened():
            raise ControlError(f"Camera index {index} did not open. Run cam_scan.py.")

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self):
        self.cap.release()


class YoloDetector:
    def __init__(self, weights):
        from ultralytics import YOLO
        self.model = YOLO(weights)

    def detect(self, frame):
        """Return ({class name: (x, y)} of the most confident box per class, annotated image)."""
        result = self.model(frame, imgsz=960, conf=0.5, verbose=False)[0]
        found, best = {}, {}
        for box in result.boxes:
            name, conf = result.names[int(box.cls)], float(box.conf)
            if conf >= MIN_CONFIDENCE and conf > best.get(name, 0):
                best[name] = conf
                x, y, _, _ = box.xywh[0].tolist()
                found[name] = (x, y)
        return found, result.plot()


class ThreadedCamera(threading.Thread):
    """Reads one camera continuously in the background; latest() returns the newest frame.
    Used for the camera 2 picture on the display, so a slow camera never slows the control loop."""

    def __init__(self, index):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.frame, self.stamp, self.running = None, 0.0, True
        self.lock = threading.Lock()

    def run(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            with self.lock:
                self.frame, self.stamp = frame, time.monotonic()

    def latest(self):
        with self.lock:  # None if nothing arrived for 2 s (camera unplugged or stuck)
            if self.frame is None or time.monotonic() - self.stamp > 2.0:
                return None
            return self.frame

    def close(self):
        self.running = False
        self.join(1)
        self.cap.release()


class RealArm:
    """The follower arm through windows_arm.py (same serial code that replayed your poses)."""

    def __init__(self, port_name):
        import serial
        import windows_arm
        self.wa = windows_arm
        try:
            self.port = serial.Serial(port_name, 1_000_000, timeout=0.1)
        except serial.SerialException as error:
            raise ArmError(f"Cannot open {port_name}: {error}")
        self.arm = windows_arm.Arm(self.port)
        self.on = False

    @staticmethod
    def _guard(action):
        try:
            return action()
        except SystemExit as stop:  # windows_arm stops with sys.exit(message)
            raise ArmError(str(stop.code))
        except (RuntimeError, OSError) as error:
            raise ArmError(str(error))

    def enable(self):
        def action():
            wa = self.wa
            self.arm.check_follower()
            self.arm.hold()  # so nothing jumps when torque turns on
            self.arm.write_all(wa.SPEED, {i: (300).to_bytes(2, "little") for i in wa.RANGES})
            self.arm.write_all(wa.ACCEL, {i: bytes([20]) for i in wa.RANGES})
            self.arm.torque(True)
        self._guard(action)
        self.on = True

    def go(self, name, joints):
        self._guard(lambda: self.wa.move(self.arm, joints))

    def hold(self):
        if self.on:
            self._guard(self.arm.hold)


class DryRunArm:
    def enable(self):
        print("[dry-run] arm torque on")

    def go(self, name, joints):
        print(f"[dry-run] move to {name}")
        time.sleep(1.0)

    def hold(self):
        pass


class Ui:
    """One window sized for the 7-inch display: camera 1 and camera 2 side by side on top,
    the message for the person below (--screen WIDTHxHEIGHT, default 1024x600)."""

    def __init__(self, screen=(1024, 600), display_x=None, fullscreen=False,
                 camera_index=1, cam2_index=None):
        self.w, self.h = screen
        self.camera_index, self.cam2_index = camera_index, cam2_index
        self.s = self.h / 600.0
        self.margin = max(4, int(8 * self.s))
        self.cam_w = (self.w - 3 * self.margin) // 2
        self.cam_h = self.cam_w * 9 // 16
        self.text_y = 2 * self.margin + self.cam_h
        self.strip_h = int(72 * self.s)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, self.w, self.h)
        if display_x is not None:  # second screen: move there first, then full screen
            cv2.moveWindow(WINDOW, display_x, 0)
        if display_x is not None or fullscreen:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def size(self, text, scale, thickness):
        return cv2.getTextSize(text, 0, scale * self.s, max(1, int(thickness * self.s)))[0][0]

    def put(self, img, text, x, y, scale, color, thickness=2):
        cv2.putText(img, text, (int(x), int(y)), 0, scale * self.s, color,
                    max(1, int(thickness * self.s)))

    def wrap(self, text, scale, thickness, max_width):
        lines, line = [], ""
        for word in text.split():
            trial = (line + " " + word).strip()
            if self.size(trial, scale, thickness) <= max_width:
                line = trial
            else:
                lines.append(line)
                line = word
        lines.append(line)
        return [text for text in lines if text]

    def place(self, canvas, frame, slot, label):
        x, y = self.margin + slot * (self.cam_w + self.margin), self.margin
        if frame is None:
            cv2.rectangle(canvas, (x, y), (x + self.cam_w, y + self.cam_h), (45, 45, 45), -1)
            self.put(canvas, "no image", x + (self.cam_w - self.size("no image", 0.9, 2)) / 2,
                     y + self.cam_h / 2, 0.9, GREY)
        else:
            canvas[y:y + self.cam_h, x:x + self.cam_w] = cv2.resize(
                frame, (self.cam_w, self.cam_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(canvas, (x, y), (x + self.size(label, 0.55, 1) + 12, y + int(26 * self.s)),
                      (0, 0, 0), -1)
        self.put(canvas, label, x + 6, y + 19 * self.s, 0.55, WHITE, 1)

    def show(self, view, found, headline, detail, color, instruction="", reference=None,
             cam2_frame=None):
        # drawn on the full-size camera 1 image first
        for name, ring in ((NOSE, GREEN), (SWAB, YELLOW)):
            if reference and name in reference:
                x, y = reference[name]
                cv2.circle(view, (int(x), int(y)), MAX_DISTANCE, ring, 2)
        for x, y in found.values():
            cv2.circle(view, (int(x), int(y)), 5, (0, 0, 255), -1)
        if SWAB in found and NOSE in found:
            (sx, sy), (nx, ny) = found[SWAB], found[NOSE]
            cv2.line(view, (int(sx), int(sy)), (int(nx), int(ny)), YELLOW, 2)
            cv2.putText(view, f"gap {math.dist(found[SWAB], found[NOSE]):.0f} px",
                        (int((sx + nx) / 2), int((sy + ny) / 2) - 10), 0, 0.7, YELLOW, 2)

        canvas = np.zeros((self.h, self.w, 3), np.uint8)
        self.place(canvas, view, 0, f"CAM 1 (index {self.camera_index})")
        label2 = "CAM 2 (not connected)" if self.cam2_index is None else \
            f"CAM 2 (index {self.cam2_index})"
        self.place(canvas, cam2_frame, 1, label2)

        # the message for the person (area 3 in the sketch)
        bottom = self.h - self.strip_h
        cv2.rectangle(canvas, (0, self.text_y), (self.w, bottom),
                      tuple(int(c * 0.3) for c in color), -1)
        lines = self.wrap(instruction, 1.6, 4, self.w - 4 * self.margin)[:3]
        pitch = 72 * self.s
        top = self.text_y + (bottom - self.text_y - pitch * len(lines)) / 2
        for i, line in enumerate(lines):
            self.put(canvas, line, (self.w - self.size(line, 1.6, 4)) / 2,
                     top + pitch * (i + 1) - 18 * self.s, 1.6, WHITE, 4)

        # small grey lines for the operator
        for i, line in enumerate(self.wrap(f"{headline}: {detail}", 0.5, 1, self.w - 40)[:2]):
            self.put(canvas, line, 20, bottom + (22 + 22 * i) * self.s, 0.5, GREY, 1)
        self.put(canvas, "Proof of concept - dummy head only", 20, self.h - 8 * self.s, 0.45,
                 GREY, 1)
        cv2.imshow(WINDOW, canvas)

        pressed = cv2.waitKey(1)
        if pressed == -1:
            return None
        pressed &= 0xFF
        return chr(pressed).lower() if pressed < 128 else None


# ---------------------------------------------------------------- the state machine

class Controller:
    def __init__(self, camera, detector, arm, effector, cam2, ui, poses, cfg, reference,
                 cam2_view=None):
        self.camera, self.detector, self.arm = camera, detector, arm
        self.effector, self.cam2, self.ui = effector, cam2, ui
        self.poses, self.cfg, self.reference = poses, cfg, reference
        self.cam2_view = cam2_view
        self.state, self.phase, self.sequence, self.index = "IDLE", "to_nose", TO_NOSE, 0
        self.ok_frames, self.reason, self.message = 0, "", ""
        self.code = ""
        self.torque_on, self.recovering, self.can_go_home = False, False, False
        self.effector_running = False
        self.cycles = 0
        self.cooldown_end = self.gate_deadline = self.effector_deadline = 0.0

    # --- main loop
    def run(self):
        while True:
            frame = self.camera.read()
            if frame is None:
                raise ControlError("Camera 1 gave no image")
            found, view = self.detector.detect(frame)
            headline, detail, color = self.status()
            cam2_frame = self.cam2_view.latest() if self.cam2_view else None
            key = self.ui.show(view, found, headline, detail, color,
                               self.instruction(), self.reference, cam2_frame)
            if key == "q":
                return
            self.step(found, key)

    def step(self, found, key):
        running = ("ARM_CONFIRM", "CONFIRM_MOVE", "GATE", "EFFECTOR", "COOLDOWN")
        if key == "x" and self.state in running:
            self.stop("Stopped by operator")
            return
        getattr(self, "on_" + self.state.lower())(found, key)

    def shutdown(self):
        self.halt_effector()
        self.hold_arm()

    # --- checks
    def start_check(self, found):
        self.code = ""
        if not self.reference:
            self.code = "no_ref"
            return False, "press r to save the swab and nose positions"
        for name, code in ((SWAB, "no_swab"), (NOSE, "no_nose")):
            if name not in found:
                self.code = code
                return False, f"no {name} detected"
        if math.dist(found[NOSE], self.reference[NOSE]) > MAX_DISTANCE:
            self.code = "nose_moved"
            return False, "nose has moved from its saved position"
        if math.dist(found[SWAB], self.reference[SWAB]) > MAX_DISTANCE:
            self.code = "swab_moved"
            return False, "swab is not at its saved position"
        return True, ""

    def gate_check(self, found):
        self.code = ""
        for name, code in ((SWAB, "no_swab"), (NOSE, "no_nose")):
            if name not in found:
                self.code = code
                return False, f"no {name} detected"
        if math.dist(found[NOSE], self.reference[NOSE]) > MAX_DISTANCE:
            self.code = "nose_moved"
            return False, "nose has moved from its saved position"
        gap = math.dist(found[SWAB], found[NOSE])
        if gap > self.cfg.gap_max:
            self.code = "far"
            return False, f"too far: gap {gap:.0f} px, limit {self.cfg.gap_max:.0f}. Move the dummy closer"
        if gap < self.cfg.gap_min:
            self.code = "close"
            return False, f"too close: gap {gap:.0f} px, minimum {self.cfg.gap_min:.0f}. Move the dummy back"
        ok, text = self.cam2.check()
        if not ok:
            self.code = "cam2"
            return False, text
        return True, f"gap {gap:.0f} px, {text}"

    # --- state handlers
    def on_idle(self, found, key):
        if key == "r":
            self.save_reference(found)
        ok, self.reason = self.start_check(found)
        self.ok_frames = self.ok_frames + 1 if ok else 0
        ready = self.ok_frames >= STABLE_FRAMES
        auto_go = self.cfg.auto_restart and self.cycles > 0 and ready
        if ready and (key == "g" or auto_go):
            self.phase, self.sequence, self.index, self.recovering = "to_nose", TO_NOSE, 0, False
            self.state = "CONFIRM_MOVE" if self.torque_on else "ARM_CONFIRM"

    def on_arm_confirm(self, found, key):
        if key == "y":
            try:
                self.arm.enable()
            except ArmError as error:
                self.fail(str(error))
                return
            self.torque_on = True
            self.state = "CONFIRM_MOVE"

    def on_confirm_move(self, found, key):
        if (self.cfg.auto and not self.recovering) or key == "y":
            self.state = "MOVING"

    def on_moving(self, found, key):
        name = self.sequence[self.index]
        try:
            self.arm.go(name, self.poses[name])
        except ArmError as error:
            self.fail(f"{name}: {error}")
            return
        self.index += 1
        if self.index < len(self.sequence):
            self.state = "CONFIRM_MOVE"
        elif self.phase == "to_nose":
            self.state, self.ok_frames, self.reason = "GATE", 0, "checking..."
            self.gate_deadline = now() + self.cfg.gate_timeout
        elif self.recovering:
            self.recovering, self.state, self.ok_frames = False, "IDLE", 0
        else:
            self.cycles += 1
            self.state = "COOLDOWN"
            self.cooldown_end = now() + self.cfg.wait

    def on_gate(self, found, key):
        ok, self.reason = self.gate_check(found)
        self.ok_frames = self.ok_frames + 1 if ok else 0
        ready = self.ok_frames >= STABLE_FRAMES
        if ready and (self.cfg.auto or key == "y"):
            try:
                self.effector.start()
            except Exception as error:
                self.fail(f"End effector link: {error}")
                return
            self.effector_running = True
            self.effector_deadline = now() + self.cfg.effector_timeout
            self.state = "EFFECTOR"
        elif not ready and now() > self.gate_deadline:
            self.stop(f"No go within {self.cfg.gate_timeout:.0f} s: {self.reason}")

    def on_effector(self, found, key):
        try:
            status = self.effector.status()
        except Exception as error:
            self.fail(f"End effector link: {error}")
            return
        if status == "done":
            self.effector_running = False
            self.phase, self.sequence, self.index, self.state = "after", AFTER, 0, "CONFIRM_MOVE"
        elif status != "busy":
            self.fail(f"End effector: {status}")
        elif now() > self.effector_deadline:
            self.fail("End effector did not report done in time")

    def on_cooldown(self, found, key):
        if now() >= self.cooldown_end:
            self.state, self.ok_frames = "IDLE", 0

    def on_stopped(self, found, key):
        if key == "h" and self.can_go_home:
            self.phase, self.sequence, self.index = "after", AFTER, 0
            self.recovering, self.state = True, "CONFIRM_MOVE"

    def on_error(self, found, key):
        pass  # only q: restart the program after fixing the cause

    # --- helpers
    def save_reference(self, found):
        if SWAB in found and NOSE in found:
            self.reference = {SWAB: found[SWAB], NOSE: found[NOSE]}
            with open(REFERENCE_FILE, "w") as f:
                json.dump(self.reference, f)
            self.ok_frames = 0

    def halt_effector(self):
        if self.effector_running:
            self.effector_running = False
            try:
                self.effector.stop()
            except Exception:
                pass

    def hold_arm(self):
        try:
            self.arm.hold()
        except ControlError:
            pass

    def stop(self, message):
        self.halt_effector()
        self.hold_arm()
        self.state, self.message, self.can_go_home = "STOPPED", message, self.torque_on

    def fail(self, message):
        self.halt_effector()
        self.hold_arm()
        self.state, self.message = "ERROR", message

    def instruction(self):
        """What the display tells the person standing at it (short and plain)."""
        s, code = self.state, self.code
        align = "Please come closer and align your head with the markings."
        if s == "IDLE":
            if self.ok_frames >= STABLE_FRAMES:
                return "Ready. Please stay where you are."
            return align if code in ("no_nose", "nose_moved") else "Please wait. Getting ready."
        if s in ("ARM_CONFIRM", "CONFIRM_MOVE", "MOVING"):
            return "Process started. Please do not move."
        if s == "GATE":
            if self.ok_frames >= STABLE_FRAMES:
                return "Please do not move."
            return {"far": align,
                    "close": "Please move back a little.",
                    "no_nose": align,
                    "nose_moved": align,
                    "cam2": self.reason}.get(code, "Please do not move.")
        if s == "EFFECTOR":
            return "Process in progress. Please do not move."
        if s == "COOLDOWN":
            return "Process completed. You may leave. Have a nice day!"
        return "Paused. Please wait for the operator."

    def status(self):
        s = self.state
        name = self.sequence[self.index] if self.index < len(self.sequence) else ""
        if s == "IDLE":
            if self.ok_frames >= STABLE_FRAMES:
                return "READY", "Swab and nose in position. Press g to start the cycle.", GREEN
            return "WAITING", self.reason or "checking...", ORANGE
        if s == "ARM_CONFIRM":
            return "CLEAR THE AREA", "Press y to turn the arm torque on (x = cancel).", ORANGE
        if s == "CONFIRM_MOVE":
            how = "Moving automatically." if self.cfg.auto and not self.recovering else \
                "Press y to move (x = stop)."
            return f"NEXT: {name}", how, WHITE
        if s == "MOVING":
            return f"MOVING: {name}", "Arm is moving. The power switch is the emergency stop.", WHITE
        if s == "GATE":
            if self.ok_frames >= STABLE_FRAMES:
                go = "Starting the end effector." if self.cfg.auto else \
                    "Press y to start the end effector (x = stop)."
                return "READY AT NOSE", f"{self.reason}. {go}", GREEN
            return "HOLD", self.reason, ORANGE
        if s == "EFFECTOR":
            return "END EFFECTOR RUNNING", "No arm moves until it reports done (x = stop).", WHITE
        if s == "COOLDOWN":
            return "CYCLE DONE", f"Next check in {max(0, self.cooldown_end - now()):.0f} s.", GREEN
        if s == "STOPPED":
            more = " Press h to go home, q to quit." if self.can_go_home else " Press q to quit."
            return "STOPPED", self.message + more, RED
        return "ERROR", self.message + " Arm is holding. Press q to quit.", RED


# ---------------------------------------------------------------- startup

def load_poses(path):
    import windows_arm
    return {pose["name"]: pose["joints"] for pose in windows_arm.load(path)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--port", help="follower COM port, e.g. COM13 (not needed with --dry-run)")
    p.add_argument("--dry-run", action="store_true", help="no arm: moves are only printed")
    p.add_argument("--poses", default="poses_spot1.json")
    p.add_argument("--model", default=r"runs\detect\swab_nose2\weights\best.pt")
    p.add_argument("--camera", type=int, default=1, help="stationary camera index")
    p.add_argument("--gap-max", type=float, required=True,
                   help="largest swab_tip to nose_tip gap in pixels that counts as in position")
    p.add_argument("--gap-min", type=float, default=0, help="smallest allowed gap in pixels")
    p.add_argument("--end-effector", default="fake", help="'fake' or the COM port of its controller")
    p.add_argument("--fake-seconds", type=float, default=6, help="duration of the fake end effector")
    p.add_argument("--effector-timeout", type=float, default=60, help="seconds until 'done' is overdue")
    p.add_argument("--cam2", default="off", choices=["off", "on"],
                   help="use camera 2 in the distance gate (not built yet, keep off)")
    p.add_argument("--cam2-view", type=int, help="index of camera 2: only shows its picture on the display")
    p.add_argument("--wait", type=float, default=120, help="seconds between cycles")
    p.add_argument("--gate-timeout", type=float, default=60, help="seconds to wait at the nose for READY")
    p.add_argument("--auto", action="store_true", help="no key needed for each move or the end effector")
    p.add_argument("--auto-restart", action="store_true", help="start the next cycle by itself")
    p.add_argument("--screen", default="1024x600",
                   help="resolution of the 7-inch display, e.g. 1024x600 or 800x480")
    p.add_argument("--fullscreen", action="store_true", help="full-screen window (also for mirrored screens)")
    p.add_argument("--display-x", type=int, help="x position of a second (extended) screen, e.g. 1920")
    args = p.parse_args()
    if not args.dry_run and not args.port:
        sys.exit("Give --port COMxx for the arm, or use --dry-run.")

    poses = load_poses(args.poses)
    missing = [n for n in TO_NOSE + AFTER if n not in poses]
    if missing:
        sys.exit(f"{args.poses} has no pose named: {', '.join(missing)}")
    reference = {}
    if os.path.exists(REFERENCE_FILE):
        with open(REFERENCE_FILE) as f:
            reference = json.load(f)
    try:
        cam2 = make_cam2(args.cam2)
    except NotImplementedError as error:
        sys.exit(str(error))

    cam2_view = None
    if args.cam2_view is not None:
        cam2_view = ThreadedCamera(args.cam2_view)
        if cam2_view.cap.isOpened():
            cam2_view.start()
        else:
            print(f"Camera 2 (index {args.cam2_view}) did not open: the display shows 'no image'.")
            cam2_view.cap.release()
            cam2_view = None
    try:
        arm = DryRunArm() if args.dry_run else RealArm(args.port)
        controller = Controller(Camera(args.camera), YoloDetector(args.model), arm,
                                make_end_effector(args.end_effector, args.fake_seconds),
                                cam2, Ui(tuple(int(v) for v in args.screen.lower().split("x")),
                                         args.display_x, args.fullscreen, args.camera,
                                         args.cam2_view),
                                poses, args, reference, cam2_view)
    except ControlError as error:
        sys.exit(str(error))
    try:
        controller.run()
    except ControlError as error:
        print("STOPPED:", error)
    finally:
        controller.shutdown()
        controller.camera.close()
        if cam2_view:
            cam2_view.close()
        cv2.destroyAllWindows()
    print("Arm torque stays on and holds its last position." if controller.torque_on
          else "Arm torque was never turned on.")


if __name__ == "__main__":
    main()