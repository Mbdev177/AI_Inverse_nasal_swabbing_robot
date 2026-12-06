import cv2

for i in range(5):
    cam = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    ok, frame = cam.read()
    if ok:
        name = f"camera_{i}.jpg"
        cv2.imwrite(name, frame)
        print("Camera", i, "works, saved", name)
    cam.release()