"""Camera-count dropdown opens a complete separate window for each camera."""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import modules.globals as settings
import modules.ui as ui
from modules.camera_lane import bind, lane, reset
from modules.processors.frame import face_swapper as swapper
from modules.processors.frame.occluder import prepare


class CameraCountGuiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        settings.camera_count = 1
        ui._CAMERA_WINDOWS[:] = [None, None, None]
        ui._LIVE_PREVIEWS[:] = [None, None, None]
        ui._MAIN = None

    def tearDown(self):
        ui._apply_camera_count(1)
        for window in list(ui._CAMERA_WINDOWS):
            if window is not None:
                window.close()
                window.deleteLater()
        ui._CAMERA_WINDOWS[:] = [None, None, None]
        ui._MAIN = None
        settings.camera_count = 1

    def _open_main(self):
        patches = [
            patch.object(ui, "load_switch_states"),
            patch.object(ui, "save_switch_states"),
            patch.object(ui, "get_available_cameras", return_value=([0, 2, 4], ["Cam A", "Cam B", "Cam C"])),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        window = ui.MainWindow(lambda: None, lambda: None)
        ui._MAIN = window
        ui._CAMERA_WINDOWS[0] = window
        self.addCleanup(window.deleteLater)
        return window

    def test_dropdown_lists_one_two_and_three(self):
        window = self._open_main()
        self.assertEqual(
            [window.cb_camera_count.itemText(i) for i in range(window.cb_camera_count.count())],
            ["1", "2", "3"],
        )
        self.assertIsNone(ui._CAMERA_WINDOWS[1])
        self.assertIsNone(ui._CAMERA_WINDOWS[2])

    def test_two_cameras_open_a_second_complete_window(self):
        window = self._open_main()
        window.cb_camera_count.setCurrentText("2")
        second = ui._CAMERA_WINDOWS[1]
        self.assertIsNotNone(second)
        self.assertEqual(second.windowTitle(), "Camera 2")
        self.assertIsNot(second.btn_live, window.btn_live)
        self.assertIsNot(second.btn_select_source, window.btn_select_source)
        self.assertIsNot(second.cb_camera, window.cb_camera)
        self.assertIsNot(second.s_forehead, window.s_forehead)
        self.assertIsNot(second.cb_enhancer, window.cb_enhancer)
        self.assertTrue(hasattr(second, "btn_start"))
        self.assertFalse(hasattr(second, "cb_camera_count"))
        self.assertIsNone(ui._CAMERA_WINDOWS[2])

    def test_three_cameras_open_a_third_complete_window(self):
        window = self._open_main()
        window.cb_camera_count.setCurrentText("3")
        third = ui._CAMERA_WINDOWS[2]
        self.assertIsNotNone(ui._CAMERA_WINDOWS[1])
        self.assertIsNotNone(third)
        self.assertEqual(third.windowTitle(), "Camera 3")
        self.assertIsNot(third.btn_live, window.btn_live)
        self.assertEqual(third.sw_hdmi.text(), "Laptop DisplayPort 2")

    def test_returning_to_one_camera_closes_the_extra_windows(self):
        window = self._open_main()
        window.cb_camera_count.setCurrentText("3")
        window.cb_camera_count.setCurrentText("1")
        self.assertIsNone(ui._CAMERA_WINDOWS[1])
        self.assertIsNone(ui._CAMERA_WINDOWS[2])
        self.assertEqual(settings.camera_count, 1)

    def test_starting_camera_two_leaves_camera_one_live(self):
        import time
        from unittest.mock import patch

        class _StubCapture:
            def __init__(self, device_index=0):
                self.device_index = device_index
                self.actual_width = 16
                self.actual_height = 16
                self.actual_fps = 30.0
                self.released = False
                self.measure_fps = None

            def start(self, width=0, height=0, fps=0, measure_fps=True):
                self.measure_fps = measure_fps
                return True

            def read(self):
                time.sleep(0.02)
                import numpy as np
                return True, np.zeros((16, 16, 3), dtype=np.uint8)

            def release(self):
                self.released = True

        window = self._open_main()
        window.cb_camera_count.setCurrentText("2")
        modules_globals_source = "/tmp/dlc-source-a.jpg"
        ui._CAMERA_WINDOWS[0]._lane().source_path = modules_globals_source
        ui._CAMERA_WINDOWS[1]._lane().source_path = "/tmp/dlc-source-b.jpg"
        with patch.object(ui, "VideoCapturer", _StubCapture), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: []), \
             patch.object(ui, "detect_one_face_fast", lambda *_: None), \
             patch.object(ui, "WORKER_SHUTDOWN_GRACE_MS", 50):
            ui._open_lane_preview(0, 0)
            first = ui._LIVE_PREVIEWS[0]
            self.assertIsNotNone(first)
            self.assertTrue(first._cap.measure_fps)
            ui._open_lane_preview(1, 2)
            second = ui._LIVE_PREVIEWS[1]
            self.addCleanup(lambda: first.close() if first is not None else None)
            self.addCleanup(lambda: second.close() if second is not None else None)
            self.assertIs(ui._LIVE_PREVIEWS[0], first)
            self.assertIsNotNone(second)
            self.assertFalse(first._cap.released)
            self.assertFalse(first._stop_event.is_set())
            self.assertIsNotNone(getattr(first, "_hdmi", None))
            self.assertFalse(second._cap.measure_fps)
            time.sleep(0.1)
            self.assertTrue(first.isVisible() or first._hdmi is not None)

    def test_starting_any_later_camera_leaves_the_others_live(self):
        import time
        from unittest.mock import patch

        class _StubCapture:
            def __init__(self, device_index=0):
                self.device_index = device_index
                self.actual_width = 16
                self.actual_height = 16
                self.actual_fps = 30.0
                self.released = False

            def start(self, width=0, height=0, fps=0, measure_fps=True):
                return True

            def read(self):
                time.sleep(0.02)
                import numpy as np
                return True, np.zeros((16, 16, 3), dtype=np.uint8)

            def release(self):
                self.released = True

        window = self._open_main()
        window.cb_camera_count.setCurrentText("3")
        with patch.object(ui, "VideoCapturer", _StubCapture), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: []), \
             patch.object(ui, "detect_one_face_fast", lambda *_: None), \
             patch.object(ui, "WORKER_SHUTDOWN_GRACE_MS", 50):
            ui._open_lane_preview(1, 2)
            second = ui._LIVE_PREVIEWS[1]
            ui._open_lane_preview(0, 0)
            first = ui._LIVE_PREVIEWS[0]
            ui._open_lane_preview(2, 4)
            third = ui._LIVE_PREVIEWS[2]
            for preview in (first, second, third):
                self.addCleanup(lambda current=preview: current.close() if current is not None else None)
            self.assertIs(ui._LIVE_PREVIEWS[0], first)
            self.assertIs(ui._LIVE_PREVIEWS[1], second)
            self.assertIs(ui._LIVE_PREVIEWS[2], third)
            for preview in (first, second, third):
                self.assertFalse(preview._cap.released)
                self.assertFalse(preview._stop_event.is_set())
                self.assertIsNotNone(getattr(preview, "_hdmi", None))

    def test_a_camera_chosen_in_one_window_is_unavailable_in_the_other(self):
        window = self._open_main()
        window.cb_camera_count.setCurrentText("2")
        second = ui._CAMERA_WINDOWS[1]
        first_camera = window._camera_indices[window.cb_camera.currentIndex()]
        taken_row = second._camera_indices.index(first_camera)
        self.assertFalse(second.cb_camera.model().item(taken_row).isEnabled())
        own_row = second.cb_camera.currentIndex()
        self.assertTrue(second.cb_camera.model().item(own_row).isEnabled())
        window.cb_camera.setCurrentIndex(second.cb_camera.currentIndex())
        new_taken = second._camera_indices.index(
            window._camera_indices[window.cb_camera.currentIndex()]
        )
        self.assertFalse(second.cb_camera.model().item(new_taken).isEnabled())
        self.assertNotEqual(
            window._camera_indices[window.cb_camera.currentIndex()],
            second._camera_indices[second.cb_camera.currentIndex()],
        )

    def test_each_window_gets_its_own_camera(self):
        window = self._open_main()
        window.cb_camera_count.setCurrentText("3")
        chosen = []
        for index in range(3):
            other = ui._CAMERA_WINDOWS[index]
            chosen.append(other._camera_indices[other.cb_camera.currentIndex()])
        self.assertEqual(len(set(chosen)), 3)

    def test_a_third_window_waits_when_only_two_cameras_exist(self):
        patches = [
            patch.object(ui, "load_switch_states"),
            patch.object(ui, "save_switch_states"),
            patch.object(ui, "get_available_cameras", return_value=([0, 2], ["Cam A", "Cam B"])),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        window = ui.MainWindow(lambda: None, lambda: None)
        ui._MAIN = window
        ui._CAMERA_WINDOWS[0] = window
        self.addCleanup(window.deleteLater)
        window.cb_camera_count.setCurrentText("3")
        first = ui._CAMERA_WINDOWS[0]._camera_indices[ui._CAMERA_WINDOWS[0].cb_camera.currentIndex()]
        second = ui._CAMERA_WINDOWS[1]._camera_indices[ui._CAMERA_WINDOWS[1].cb_camera.currentIndex()]
        self.assertNotEqual(first, second)
        self.assertFalse(ui._CAMERA_WINDOWS[2].btn_live.isEnabled())
        self.assertTrue(ui._CAMERA_WINDOWS[0].btn_live.isEnabled())
        self.assertTrue(ui._CAMERA_WINDOWS[1].btn_live.isEnabled())

    def test_each_window_keeps_its_own_forehead_setting(self):
        window = self._open_main()
        window.cb_camera_count.setCurrentText("2")
        second = ui._CAMERA_WINDOWS[1]
        window.s_forehead.setValue(0)
        second.s_forehead.setValue(100)
        self.assertEqual(settings.forehead_height, 1.0)
        self.assertEqual(lane(0).forehead_height, 1.0)
        self.assertEqual(lane(1).forehead_height, 0.0)


class CameraLaneIsolationTest(unittest.TestCase):
    def test_paste_reads_the_bound_camera_forehead(self):
        import numpy as np
        from types import SimpleNamespace

        frame = np.full((200, 200, 3), 30, np.uint8)
        fake = np.full((128, 128, 3), 220, np.uint8)
        matrix = np.float32([[1, 0, -30], [0, 1, -40]])
        landmarks = np.full((106, 2), 100, np.float32)
        landmarks[43, 1] = 90
        face = SimpleNamespace(bbox=np.array([40, 50, 150, 160]), landmark_2d_106=landmarks)
        settings.forehead_height = 1.0
        settings.opacity = 1.0
        settings.poisson_blend = False
        settings.mouth_mask = False
        lane(1).forehead_height = 0.0
        lane(1).opacity = 1.0
        lane(1).poisson_blend = False
        lane(1).mouth_mask = False
        token = bind(lane(1))
        try:
            pasted = swapper.paste_swapped_face(frame.copy(), fake, matrix, face)
        finally:
            reset(token)
        np.testing.assert_array_equal(pasted[:81], frame[:81])

    def test_hand_state_stays_on_the_bound_camera(self):
        import numpy as np

        lane(0).hide_mask = None
        lane(0).hand_streak = 0
        lane(1).hide_mask = np.full((80, 80), 255, np.uint8)
        lane(1).hand_streak = 4
        token = bind(lane(0))
        try:
            prepare(np.zeros((32, 32, 3), np.uint8))
        finally:
            reset(token)
        self.assertIsNone(lane(0).hide_mask)
        self.assertEqual(lane(0).hand_streak, 0)
        self.assertEqual(int(lane(1).hide_mask[0, 0]), 255)
        self.assertEqual(lane(1).hand_streak, 4)


if __name__ == "__main__":
    unittest.main()
