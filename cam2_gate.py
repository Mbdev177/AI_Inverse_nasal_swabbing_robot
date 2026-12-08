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
