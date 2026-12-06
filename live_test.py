"""Live test of the trained detector on the stationary camera.

    python live_test.py runs\\detect\\swab_nose2\\weights\\best.pt
    python live_test.py runs\\detect\\swab_nose2\\weights\\best.pt 1     (camera index, default 1)

Keys (click the video window first):
    s  save the current frame (with boxes) into live_tests\\ - use it for cases that fail
    q  quit
"""
import os
import sys
import time

import cv2
from ultralytics import YOLO

weights = sys.argv[1] if len(sys.argv) > 1 else "best.pt"
camera = int(sys.argv[2]) if len(sys.argv) > 2 else 1

model = YOLO(weights)
cam = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
os.makedirs("live_tests", exist_ok=True)

fps, last = 0.0, time.time()
while True:
    ok, frame = cam.read()
    if not ok:
        print("No image from camera")
        break
    result = model(frame, imgsz=960, conf=0.5, verbose=False)[0]
    view = result.plot()

    lines = []
    for box in result.boxes:
        x, y, w, h = box.xywh[0].tolist()
        name = result.names[int(box.cls)]
        cv2.circle(view, (int(x), int(y)), 4, (0, 0, 255), -1)
        lines.append(f"{name}: ({x:.0f}, {y:.0f})  conf {float(box.conf):.2f}")

    now = time.time()
    fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
    last = now
    lines.insert(0, f"{fps:.0f} fps   s = save frame, q = quit")
    for i, text in enumerate(lines):
        cv2.putText(view, text, (10, 28 + 28 * i), 0, 0.7, (0, 255, 0), 2)
    cv2.imshow("live test", view)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("s"):
        path = f"live_tests/{time.time_ns()}.jpg"
        cv2.imwrite(path, view)
        print("saved", path)

cam.release()
cv2.destroyAllWindows()