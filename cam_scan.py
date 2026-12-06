"""List the cameras OpenCV can open (index 0-5) and save one picture from each.

    python cam_scan.py

Pictures go to cam_scan\\camera_<index>.jpg: open them to see which index is which.
Run it again after plugging in the arm camera, because indexes can shift.
Close other programs that use a camera (live_test.py, capture.py) before running.
"""
import os

import cv2

os.makedirs("cam_scan", exist_ok=True)
for index in range(6):
    cam = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cam.isOpened():
        print(f"index {index}: not available")
        continue
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    ok, frame = False, None
    for _ in range(15):  # the first frames are often dark while the camera adjusts
        ok, frame = cam.read()
    cam.release()
    if not ok or frame is None:
        print(f"index {index}: opens but gives no image")
        continue
    height, width = frame.shape[:2]
    cv2.imwrite(f"cam_scan/camera_{index}.jpg", frame)
    print(f"index {index}: {width}x{height}, saved cam_scan\\camera_{index}.jpg")