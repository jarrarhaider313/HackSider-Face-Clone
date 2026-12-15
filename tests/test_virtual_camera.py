"""The meeting camera must not slow the live preview."""
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from modules.virtual_camera import VirtualCamera  # noqa: E402


class VirtualCameraTest(unittest.TestCase):
    def test_publish_returns_without_waiting_for_a_device(self):
        camera = VirtualCamera(device="/dev/video-does-not-exist")
        self.addCleanup(camera.close)
        frame = np.zeros((16, 16, 3), np.uint8)
        started = time.perf_counter()
        for _ in range(40):
            camera.publish(frame)
        self.assertLess(time.perf_counter() - started, 0.5)
