# Handoff: ElRobot leader/follower, NormaCore Station, dataset export problem

Written Saturday 2026-12-05, 13:48 (Europe/Berlin). You are taking over from another assistant. It had no access to the user's machine or robot; everything about their system comes from what they pasted.

## 1. Goal
Teach the ElRobot arm a task (picking / manipulation / a motion) by demonstration: record leader-follower teleoperation, export a dataset, train a policy, run it on the follower. The user also wants to understand the code structure, how to change parameters and how to send positions.

User background: has worked with a Yahboom self-balancing robot (firmware flashing). Prefers clear, step-by-step instructions.

**Immediate blocker: exporting a recording with `dataset-generator`.**

## 2. Setup (reported by the user)
- Ubuntu 22.04 in VMware. Shell prompt: `yahboom@yahboom-VM`.
- ElRobot leader and follower arms (7+1 DoF, 8 ST3215 servos each; follower 12 V, leader 7.4 V).
- Both arms already calibrated in Station.
- Two USB cameras: Sonix "KD-USB Camera", ID 2c7f:4a60. `/dev/video0` and `/dev/video2` capture; `video1` and `video3` are secondary interfaces.
- Cameras offer 1920x1080, 1280x720, 640x480, 320x240 in MJPEG and YUYV.
- Corrupted images ("Failed to decode JPEG") improved a lot after VMware USB controller changes. Direct Full HD capture with ffmpeg worked.
- Web UI: http://localhost:8889
- Export was run from `~/normacore-station`, which has `dataset-generator`.
- Earlier, `station.yaml` was edited in `~/normacore` (backup `station.yaml.backup`). **Not known whether Station uses that file or one in `~/normacore-station`.**

Camera settings the user applied:
```yaml
usb-video:
  enabled: true
  resize_target: 0
  formats:
    - format: "1920x1080@30fps,mjpeg"
  frame-skip: 0
  codec: vp8
  keyframe-interval: 1s
```
Not confirmed that Station actually captures at 1080p. The Station version the user runs is unknown.

## 3. Progress
- Pressed Tag, demonstrated, found tag and frame numbers in History.
- First attempted range: 6343485 to 6686400, task "up and side".
- Latest range: 7267310 to 7378786, task "training 2".
- No successful export confirmed. No dataset checked, no training started.

## 4. Latest export attempt
```bash
./dataset-generator \
  -robot 127.0.0.1 \
  -queue inference/normvla \
  -from 7267310 \
  -to 7378786 \
  -output ~/datasets/dataset \
  -task 'training 2' \
  -episode.duration 45 \
  -episode.min-commands 100
```
Key output (13:08:15):
```
ERROR "Connection attempt failed" server_addr=127.0.0.1:8888 ... connection refused   (repeated several times)
INFO  "Connection closed/EOF/broken pipe" ...
Processing failed: failed to fetch queue bounds: failed to fetch 'from' bound:
failed to search forward from 'from' bound:
target queue inference/normvla not found between 7267310 and 7378786
```
Afterwards the user said it "just processes", showed no progress, and they stopped Station. Unclear whether that refers to this run or another, and when Station was stopped.

**Last advice given (result not yet reported):** keep Station running (`./station --web --tcp`) in one terminal and rerun the export with `-no-tui` in a second one.

## 5. Analysis
From reading the source (norma-core commit 78dd9f3, 2026-12-03; may differ from the user's binaries):
- The exporter reads the `inference-states` queue between `-from` and `-to` and looks for pointers to `inference/normvla`.
- "not found between" is raised after the search moves past the end of the range. A read returning nothing gives a different message ("no entries found"). So **the range was probably read and contained no normvla data**, despite the refused connections. This is an inference, not confirmed. The previous assistant's last reply put more weight on Station being stopped.
- normvla frames are written live, so a recording made without them likely cannot be repaired. It would need re-recording.

Possible reasons no normvla data was written:
1. `station.yaml` has no `inference` entry for `inference/normvla`.
2. With `st3215-bus: "auto"`, exactly one arm must have torque on. Zero or two means frames are skipped (log: `Skip: no_bus`).
3. No usable or time-synchronised camera images (log: `Skip: no_images`, or other `Skip:` lines). 1080p in a VM could contribute; this is a guess.

Expected config block (add only if missing):
```yaml
inference:
  - queue-id: "inference/normvla"
    shm: "/tmp/normvla"
    shm-size-mb: 12
    format: "normvla"
    st3215-bus: "auto"
    update-interval: "100ms"
```

## 6. What to ask for next
1. Output of the `-no-tui` rerun with Station running throughout.
2. `ss -ltnp | grep 8888` while Station runs.
3. The folder Station is started from, and its `station.yaml` (remove cloud keys).
4. Station terminal lines containing `Skip:`, `inference` or `ERROR`.
5. Whether mirroring was on, follower torque on, leader torque off, and cameras live during recording.

Then record a short test (about 60 s), export it and inspect it before collecting more.

## 7. Things to watch
- Station's default disk limit is 2 GB and old data is deleted. With 1080p this matters. Suggested: `--max-queue-disk-size 20G` if space allows. Restart from the same folder (`station_data` lives there by default).
- Consider `resize_target: 224` for training data.
- Episode duration default is 45 s; about 5 s minimum between episodes, 8 s recommended.
- Check video with `dataset-mp4 --input <file>.parquet --output <file>.mp4` (may need building).
- Build if needed: Go (`sudo snap install go --classic`), `make protobuf`, then `go build -o dataset-generator ./software/station/bin/dataset-generator`. Not tested.
- Suggested starting point for training: about 50 good episodes, fixed cameras.

## 8. Training and running (later)
- Code: `software/ai/smolvla_py`, written for the SO-101 arm. Needs a GPU. Whether the user has one is unknown.
- `scripts/train.py` hard-codes `STATE_DIM = 6` and `ACTION_DIM = 6`; ElRobot needs 8.
- `scripts/run_policy.py` defaults to `--motor-ids 1,2,3,4,5,6`; use `1,2,3,4,5,6,7,8`.
- Other changes may be needed. Nothing tested on ElRobot. First real run: step mode (no `--auto`), clear area, power switch in reach.

## 9. Code map (https://github.com/norma-core/norma-core)
| Path | Purpose |
|---|---|
| `software/station/bin/station/` | Main program |
| `software/station/bin/dataset-generator/` | Dataset export |
| `software/drivers/st3215/` | Servo bus |
| `software/drivers/motors-mirroring/` | Leader to follower copying |
| `software/drivers/usbvideo/` | Cameras |
| `software/drivers/inferences/` | Writes normvla data |
| `software/station/shared/station_py/` | Python client and examples |
| `software/station/examples/elrobot-ik-api/` | X, Y, Z control (Python 3.12, uv) |
| `hardware/elrobot/simulation/` | URDF |

No firmware flashing is needed for normal use: Station on the PC commands the servos over USB (TCP 8888 for scripts, 8889 for the web UI).

## 10. Sending positions
- The assistant gave the user `move_joint.py` (reads positions; moves one follower joint by up to 30 degrees with `--bus --joint --deg`). Only message encoding and range math were checked offline. The user has not reported running it.
- 4096 encoder steps = one turn.
- The bundled `example_commands.py` moves joint 1 on every connected arm, including the leader.
