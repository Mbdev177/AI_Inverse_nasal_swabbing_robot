# AI_Inverse_nasal_swabbing_robot
A hackathon prototype. It only ever worked on a 3D-printed dummy head. It is not a medical device and has never been tested on a person.

Team Members
Vignesh Prabhu Shanmugam, Tanveer Ashiq, Robin Jacob, Midhun Baby

What this is:

Hi, and thanks for looking at our project.
We wanted to see how far a small robot arm can go on a precision task where a human normally does the careful part: bringing a swab close to a nose. A recorded pose replay can already do the motion, but it is blind. It repeats the same joint numbers whether the tool is there or not, and whether the head has moved or not. So the question we worked on was: can a camera decide when it is okay to go, and when the arm should hold instead?

What we built is a pipeline on a Windows laptop:
A custome endeffector with linear movement (rack and pinion mechanism)
A YOLO detector finds the swab tip and the nose in the picture of a fixed camera.
A small state machine plays recorded arm poses, but only while the checks pass.
At the "near the nose" pose it waits for a distance check. If the check fails, the arm holds still and a 7-inch display tells the person what to do ("please come closer and align your head with the markings").
When the check passes, a start signal goes to a separate end-effector controller (a linear stage that holds the swab). The arm does nothing until that controller reports it is done.
The arm goes home, waits two minutes and starts checking again.

All of this was written in the limited time of the hackathon. It is a working skeleton with rough edges and some hard-coded values, not a finished system. The status table below says honestly which parts have been run on the real hardware and which have not.

Status
Part	Where it stands
Camera 1 detector (swab tip, nose)	Trained on 200 photos and tried live on the camera. Works on our setup, but we saw room to improve and did not have time to measure it properly. Needs retraining with the final end effector.
Arm control from Windows	Works. We drive the follower arm directly over serial and replayed recorded poses on the real arm.
Control program (main_control.py)	Run end to end in --dry-run mode (everything except the arm moves). The full loop with the real end effector has not been run.
7-inch display	Written and checked on rendered images at three resolutions. Not yet checked on the real screen when we wrote this.
End effector (linear stage)	Being 3D-printed, electronics and firmware still in progress. Our side of the interface is written and simulated, but has never talked to the real controller.
Camera 2 (camera on the end effector)	Mounted and its picture is shown on the display. There is no detector and no distance measurement from it yet.
Distance check	Currently the pixel gap between swab tip and nose in camera 1. Not converted to millimetres.
How it works

 camera 1 ──► YOLO (swab_tip, nose_tip) ──┐
                                           ▼
 saved reference positions ──►  state machine (main_control.py)  ──► status screen (7 inch)
                                           │
              ┌────────────────────────────┼─────────────────────────┐
              ▼                            ▼                         ▼
       follower arm                 end effector             camera 2 picture
   (windows_arm.py, serial)     (end_effector.py, RUN/DONE)   (display only for now)


One cycle looks like this:

Check (IDLE). Both swab_tip and nose_tip must be detected with confidence of at least 0.6, within 40 px of their saved reference positions, for 10 frames in a row. The reference positions are saved with the r key.
Move to the nose. The arm plays initial, above_tool, at_tool, grasp, lift, near_nose from poses_spot1.json. By default each move needs a keypress.
Distance gate at near_nose. The gap between swab tip and nose must be inside the allowed band, the nose must still be where it was, and the check has to hold for 10 frames in a row. Otherwise the state is HOLD: the arm stays and the display shows what to fix. After 60 s without a pass, it stops.
End effector. The program sends a start signal and the arm gets no commands until the end effector reports done (or a timeout ends in an error).
Home and wait. The arm goes to home, waits 2 minutes (configurable) and goes back to step 1.

Any missing information (no detection, camera failure, motor error, end-effector fault) means the arm holds and nothing new starts.

Hardware and software
Arm: NormaCore ElRobot follower arm (7+1 DoF, eight Feetech ST3215 servos, IDs 1 to 8, with 8 being the gripper). Joint ranges were calibrated in NormaCore Station. In the final loop we talk to the servos directly from Python at 1,000,000 baud, so Station and the Ubuntu VM are not part of it. They were only used for calibration and teleoperation.
Cameras: two USB cameras at 1280x720. Camera 1 is fixed and looks at the scene. Camera 2 sits on the end effector.
Display: Waveshare 7-inch HDMI LCD.
Computer: Windows laptop with an NVIDIA GTX 1650 (4 GB).
Software we used: Python 3.14, PyTorch 2.14.1 (CUDA 12.6 build), Ultralytics 8.4 (YOLO11n), OpenCV, pyserial.
Repository contents
File	What it does
main_control.py	The control program: state machine, distance gate, status screen.
windows_arm.py	Direct serial control of the follower: read positions, replay poses, record poses. Has range checks, motor-error checks and a hold-on-fault stop.
end_effector.py	End-effector link: a fake one for testing, and a serial one that follows the protocol below.
cam2_gate.py	Placeholder for the camera 2 distance check. Not built. --cam2 on deliberately refuses to start.
capture.py	Saves photos from camera 1 (space to save, q to quit).
make_dataset.py	Turns photos/images and photos/labels into a YOLO train/val folder and writes data.yaml. Also saves a few pictures with the boxes drawn so the class names can be checked.
live_test.py	Runs the trained detector live and shows the swab-to-nose gap. Display only, nothing moves.
cam_scan.py	Lists the cameras OpenCV can open and saves one picture from each.
two_cams.py	Measures format, frame rate and brightness of one or two cameras.
make_points.py	We type the recorded joint values in here and it writes poses_spot1.json.
vision_control.py	Our first attempt, which sent commands to a server on the Ubuntu VM. Superseded by main_control.py, kept for reference.
Setup
powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install ultralytics opencv-python pyserial

On our laptop, pip installed a CPU-only PyTorch, so training would have silently run on the CPU. We replaced it with the CUDA build and checked it:

powershell
python -m pip uninstall -y torch torchvision
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

The camera numbers Windows gives out can change when a camera is replugged. Check them with python cam_scan.py before a run, and pass the right one with --camera.

The detector, what we actually did
Data: 200 photos from camera 1 (1280x720) of the robot, the dummy head and the dummy tool, saved with capture.py. Each photo has two boxes, class 0 swab_tip and class 1 nose_tip, in YOLO format. Random 160/40 split with a fixed seed (make_dataset.py).
Model: YOLO11n starting from the pretrained weights.
Training command:
powershell
yolo detect train model=yolo11n.pt data=yolo_data\data.yaml epochs=50 patience=15 imgsz=960 batch=4 workers=2 device=0 amp=False name=swab_nose2
Why those settings: the tool is only about 24 px tall in a 720p frame, so we used imgsz=960 instead of 640 to keep it visible. batch=8 ran out of GPU memory on the 4 GB card, so we used 4. Mixed precision is switched off (amp=False) because GTX 16-series cards are known to have fp16 problems in training.
What happened: the run stopped at epoch 16 of 50 because the PC ran out of RAM (the Ubuntu VM was open at the same time). The checkpoint from epoch 13 (best.pt) is the one we used.
Numbers: on the 40 validation images, mAP50 was 1.0 and mAP50-95 was about 0.99 at epochs 13 to 15. Please read this carefully: those 40 images come from the same session and scene as the training images, so it shows the model learned our setup, not that it generalises. The live test is the better evidence, and that one was only "partly good".
Running the control program

First without the arm, to check the cameras, the display and the logic:

powershell
python main_control.py --dry-run --gap-max 150 --camera 1 --cam2-view 2 --screen 1024x600 --fullscreen

With the arm (the COM port can change, check it with python windows_arm.py ports):

powershell
python main_control.py --port COM13 --gap-max 150 --camera 1 --cam2-view 2 --screen 1024x600 --fullscreen

The value --gap-max 150 is a placeholder. Read the gap in the camera 1 picture at the position you consider "close enough" and use that (--gap-min is optional).

Keys (click the window first):

Key	Action
r	Save the current swab and nose positions as the reference (only when idle).
g	Start a cycle when the status says READY.
y	Confirm the next step: arm torque on, each move, the end-effector start.
h	After a stop, move to the home pose.
x	Stop. The arm holds and the end effector gets STOP.
q	Quit. The arm keeps holding its last position.

Useful options: --auto (no keypress for each move or the end-effector start), --auto-restart (start the next cycle by itself), --wait (seconds between cycles), --end-effector COMxx (real controller instead of the fake one), --display-x 1920 (put the window on an extended screen).

To record new poses: python windows_arm.py save COM13 poses_new.json. This releases the torque, so support the arm with your hand first.

End-effector interface

The arm side only needs three calls: start(), status() and stop(). For the real controller we propose simple text lines over USB serial (115200 baud):

Direction	Message	Meaning
PC to controller	RUN	Start the timed sequence.
PC to controller	STOP	Abort now, retract if the hardware allows.
Controller to PC	BUSY	Optional, while running.
Controller to PC	DONE	Finished and the stage is back at its start.
Controller to PC	FAULT <text>	Something went wrong.

The servos in the end effector have no position feedback, so DONE only tells us the timer ended, not that the swab is really back. See the limitations below.

Safety, what is in the code and what is not

What we did build in:

The arm never moves without confirmation by default, and torque is only switched on after an explicit keypress.
Joint targets outside the calibrated ranges are rejected, motor error flags stop the run, and a move that does not arrive in time stops and holds.
A check has to pass for 10 consecutive frames. A single good frame does nothing.
The arm gets no commands while the end effector is running.
Camera failure, lost detection, a link error or a timeout all lead to HOLD or ERROR, never to "continue anyway".

What is not there: force or contact sensing, a hardware emergency stop that is independent of the PC (the arm's power switch is our emergency stop), and any kind of safety certification. The arm's accuracy is roughly 1 to 2 cm, which is far too coarse for contact near a face. This is why everything stays on a dummy.

Known limitations
Distance is a flat pixel gap between two detections in camera 1. It is a 2D projection (so camera 1 has to look at the approach from the side), and it is not in millimetres yet.
Camera 2 does not measure anything yet. Only its picture is shown.
The end effector is not integrated. The serial side was written against our proposed protocol and has not been run against the real controller. Until then, the fake end effector just waits a few seconds.
Open-loop end effector. Without feedback we cannot confirm retraction. We would want a limit switch and a mechanical end stop on the stage.
Poses are taught, not computed. There is no inverse kinematics. Our first recording had joint 7 outside its calibrated range in some poses, and make_points.py clips it, which changes those poses by about 19 to 26 degrees. Re-record lift, near_nose and home below 2900 on joint 7 before trusting near_nose.
The detector knows our old setup. It was trained on the dummy tool and the stock gripper. The printed end effector will look different, so it needs retraining.
Frame rate. With both cameras open we measured loop rates of 5 to 8 fps and did not find the cause (shared USB bandwidth or low light are our guesses). We also have not measured the end-to-end detection speed. At that rate, "10 stable frames" takes around 1.5 to 2 seconds.
Moves block the window. While the arm moves, the window does not update and keys are ignored.
The tool is not put back by the arm. After home the gripper still holds it. For the next cycle, someone has to return it, otherwise the first check fails.
No automated tests in this repo. We checked the pieces by running them by hand and by the dry-run.
Licence of the detector. Ultralytics YOLO is AGPL-3.0. A commercial use would need their enterprise licence or a different detector.
Future work

Next, in the order we would do it:

Finish the end effector, connect its controller using the protocol above, and add a limit switch for "retracted" plus a mechanical end stop.
Collect about 200 new camera 1 photos with the real end effector (retracted and extended, different head angles and lighting) and retrain starting from the current weights. Keep a whole session aside for validation, so the numbers mean something.
Calibrate pixels to millimetres with an object of known size, and set the allowed gap from the stage's stroke length.
Collect and label camera 2 photos, train its detector, and measure the distance to the nose from it (apparent size at a fixed pose, a time-of-flight sensor, or an ArUco marker as a first reference). Then both checks have to pass.
Measure frame rate and latency properly, move to threaded capture for both cameras, and find out why two cameras together were slow.
Add a return sequence for the tool, non-blocking moves so the stop key works during a move, logging of every cycle, and automated tests.

Further out:

Camera calibration and hand-eye calibration, plus inverse kinematics (the URDF is in the NormaCore repository), so the arm can correct itself in small supervised steps from what its own camera sees instead of replaying taught poses.
Estimate the orientation of the nose, not only its position. That would need extra keypoint labels (nostrils, nose tip, bridge) and a pose model.
Force or contact sensing and a compliant end effector. Anything beyond a dummy would also need independent hardware safety and proper validation, and that is outside what this repository tries to do.
Credits and licences
Arm hardware and software: NormaCore (ElRobot).
Detector: Ultralytics YOLO (AGPL-3.0).
Parts of the code were written with help from an AI assistant (Claude). We ran and adjusted them on our own hardware.
Repository licence: to be decided. Please keep the AGPL note above in mind when choosing one.
