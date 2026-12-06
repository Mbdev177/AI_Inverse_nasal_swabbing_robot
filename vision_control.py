"""WINDOWS side: detect tool and nose, then ask the Ubuntu robot server to move.

    python vision_control.py --ip VM_IP --token mysecret --model best.pt

Keys (click the video window first):
    1 2 3 4  save the tool's current position as spot1..spot4
    n        save the nose's current position
    g        go: run the sequence for the spot where the tool is
    s        stop
    q        quit
"""
import argparse
import json
import math
import os
import socket

SPOTS_FILE = "spots.json"
MAX_DISTANCE = 40    # pixels from a saved position
STABLE_FRAMES = 10   # detection must stay in place this many frames
MIN_CONFIDENCE = 0.6


def send(ip, token, cmd, **extra):
    try:
        with socket.create_connection((ip, 9000), timeout=3) as s:
            s.sendall((json.dumps({"token": token, "cmd": cmd, **extra}) + "\n").encode())
            return s.makefile().readline().strip()
    except OSError as error:
        return f"no connection: {error}"


def best_detections(result):
    """{class name: (x, y)} using the most confident box of each class."""
    boxes = result.obb if result.obb is not None else result.boxes
    if boxes is None:
        return {}
    xy = boxes.xywhr if result.obb is not None else boxes.xywh
    found = {}
    for row, cls, conf in zip(xy.tolist(), boxes.cls.tolist(), boxes.conf.tolist()):
        name = result.names[int(cls)].lower()
        if conf >= MIN_CONFIDENCE and conf > found.get(name, (0, None))[0]:
            found[name] = (conf, (row[0], row[1]))
    return {name: value[1] for name, value in found.items()}


def which_spot(point, spots):
    near = [(math.dist(point, p), name) for name, p in spots.items() if name.startswith("spot")]
    if not near:
        return None
    distance, name = min(near)
    return name if distance <= MAX_DISTANCE else None


def ready_spot(found, spots):
    """Return (spot, "") if it is safe to go, otherwise (None, reason)."""
    if "tool" not in found:
        return None, "no tool"
    if "nose" not in found:
        return None, "no nose"
    if "nose" not in spots:
        return None, "press n to save the nose position"
    if math.dist(found["nose"], spots["nose"]) > MAX_DISTANCE:
        return None, "nose has moved"
    spot = which_spot(found["tool"], spots)
    return (spot, "") if spot else (None, "tool is not on a saved spot")


def main():
    import cv2
    from ultralytics import YOLO

    p = argparse.ArgumentParser()
    p.add_argument("--ip", required=True)
    p.add_argument("--token", required=True)
    p.add_argument("--model", default="best.pt")
    p.add_argument("--camera", type=int, default=1)
    a = p.parse_args()

    model = YOLO(a.model)
    spots = {}
    if os.path.exists(SPOTS_FILE):
        with open(SPOTS_FILE) as f:
            spots = json.load(f)
    cam = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print("Robot server:", send(a.ip, a.token, "ping"))

    last, count, message = None, 0, ""
    while True:
        ok, frame = cam.read()
        if not ok:
            print("No image from camera")
            break
        result = model(frame, verbose=False)[0]
        found = best_detections(result)
        spot, reason = ready_spot(found, spots)
        count = count + 1 if spot and spot == last else (1 if spot else 0)
        last = spot

        view = result.plot()
        for name, (x, y) in spots.items():
            cv2.circle(view, (int(x), int(y)), MAX_DISTANCE, (0, 255, 255), 2)
            cv2.putText(view, name, (int(x), int(y)), 0, 0.7, (0, 255, 255), 2)
        status = f"READY {spot}" if count >= STABLE_FRAMES else (reason or "checking...")
        cv2.putText(view, f"{status}   {message}", (10, 30), 0, 0.8, (0, 255, 0), 2)
        cv2.imshow("vision control", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            message = send(a.ip, a.token, "stop")
        elif key == ord("g"):
            message = (send(a.ip, a.token, "run", spot=spot)
                       if count >= STABLE_FRAMES else "not ready")
        elif key in map(ord, "1234n"):
            name = "nose" if key == ord("n") else "spot" + chr(key)
            target = "nose" if key == ord("n") else "tool"
            if target in found:
                spots[name] = found[target]
                with open(SPOTS_FILE, "w") as f:
                    json.dump(spots, f, indent=2)
                message = f"saved {name}"
            else:
                message = f"no {target} detected"

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
