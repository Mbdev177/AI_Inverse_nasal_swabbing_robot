import os, time, cv2

os.makedirs("photos", exist_ok=True)
cam = cv2.VideoCapture(1, cv2.CAP_DSHOW)   # try 1 or 2 for another camera
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    ok, frame = cam.read()
    if not ok:
        print("No image from camera")
        break
    cv2.imshow("SPACE = save, q = quit", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord(" "):
        cv2.imwrite(f"photos/{time.time_ns()}.jpg", frame)
        print("saved")
    elif key == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()