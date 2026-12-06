"""Camera 2 (arm camera) distance gate for main_control.py. PLACEHOLDER: not built yet.

To be written once the arm-camera photos are labelled and a detector is trained. Interface:

    gate = make_cam2("on")
    ok, text = gate.check()
        Called on every frame while the arm holds at near_nose.
        ok   True only if the nose is detected and its distance is inside the tolerance
        text short message for the display, e.g. "nose too far: box 80 px, need 120-160 px"

Rules for the real version: any doubt (no detection, camera error, low confidence) returns
(False, reason). Never return True when nothing was measured.
"""


class Cam2Off:
    """Used with --cam2 off (default): camera 2 is not checked at all."""

    def check(self):
        return True, "cam2 not used"


class Cam2Gate:
    def __init__(self):
        raise NotImplementedError(
            "cam2_gate.Cam2Gate is not built yet. Run with --cam2 off until the arm-camera "
            "detector exists.")

    def check(self):
        raise NotImplementedError


def make_cam2(mode):
    return Cam2Off() if mode == "off" else Cam2Gate()
