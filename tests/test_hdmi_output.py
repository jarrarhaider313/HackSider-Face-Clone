import unittest

import numpy as np

from modules.hdmi_output import (
    frame_for_output,
    laptop_feed_slot,
    monitor_output,
    parse_xrandr,
    port_plan,
)
import modules.hdmi_output as hdmi_output

THIS_PC = """\
Screen 0: minimum 8 x 8, current 2560 x 1440, maximum 32767 x 32767
HDMI-0 disconnected (normal left inverted right x axis y axis)
DP-0 connected primary 2560x1440+0+0 (normal left inverted right x axis y axis) 597mm x 336mm
   2560x1440     59.95*+
   1920x1080     60.00
"""

CAPTURE_OFF = """\
HDMI-0 connected (normal left inverted right x axis y axis)
   1920x1080     60.00 +
   1280x720      60.00
DP-0 connected primary 2560x1440+0+0 (normal left inverted right x axis y axis)
   2560x1440     59.95*+
"""

CAPTURE_ON = """\
HDMI-0 connected 1920x1080+2560+0 (normal left inverted right x axis y axis) 530mm x 300mm
   1920x1080     60.00*+
DP-0 connected primary 2560x1440+0+0 (normal left inverted right x axis y axis)
   2560x1440     59.95*+
"""

MIRRORED = """\
HDMI-0 connected 2560x1440+0+0 (normal left inverted right x axis y axis)
   2560x1440     59.95*+
   1920x1080     60.00
DP-0 connected primary 2560x1440+0+0 (normal left inverted right x axis y axis)
   2560x1440     59.95*+
"""

HDMI_PRIMARY = """\
HDMI-0 connected primary 1920x1080+2560+0 (normal left inverted right x axis y axis)
   1920x1080     60.00*+
DP-0 connected 2560x1440+0+0 (normal left inverted right x axis y axis)
   2560x1440     59.95*+
DP-5 connected 1920x1080+4480+0 (normal left inverted right x axis y axis)
   1920x1080     60.00*+
"""


class HdmiPlanTest(unittest.TestCase):
    def setUp(self):
        hdmi_output._monitor_name = None

    def test_disconnected_hdmi_is_left_alone(self):
        self.assertIsNone(port_plan(parse_xrandr(THIS_PC), "HDMI"))

    def test_plugged_in_card_is_turned_on_beside_the_monitor(self):
        plan = port_plan(parse_xrandr(CAPTURE_OFF), "HDMI")
        self.assertEqual(plan, ("enable", "HDMI-0", "1920x1080", "DP-0"))

    def test_extended_hdmi_is_used_as_it_is(self):
        plan = port_plan(parse_xrandr(CAPTURE_ON), "HDMI")
        self.assertEqual(plan[0], "use")
        self.assertEqual(plan[1:], ("HDMI-0", 2560, 0, 1920, 1080))

    def test_a_copy_of_this_monitor_is_moved_aside(self):
        plan = port_plan(parse_xrandr(MIRRORED), "HDMI")
        self.assertEqual(plan[0], "enable")
        self.assertEqual(plan[2], "1920x1080")

    def test_the_monitor_displayport_is_not_a_laptop_feed(self):
        self.assertIsNone(port_plan(parse_xrandr(THIS_PC), "DP"))

    def test_a_free_displayport_is_turned_on_for_laptop_b(self):
        text = THIS_PC + """\
DP-1 connected (normal left inverted right x axis y axis)
   1920x1080     60.00 +
   1280x720      60.00
"""
        plan = port_plan(parse_xrandr(text), "DP")
        self.assertEqual(plan, ("enable", "DP-1", "1920x1080", "DP-0"))

    def test_hdmi_stays_a_laptop_feed_when_it_becomes_primary(self):
        outputs = parse_xrandr(HDMI_PRIMARY)
        self.assertEqual(monitor_output(outputs), "DP-0")
        plan = port_plan(outputs, "HDMI")
        self.assertEqual(plan[0], "use")
        self.assertEqual(plan[1:], ("HDMI-0", 2560, 0, 1920, 1080))

    def test_the_monitor_is_not_a_laptop_feed_when_hdmi_is_primary(self):
        outputs = parse_xrandr(HDMI_PRIMARY)
        self.assertEqual(port_plan(outputs, "DP", 0)[1], "DP-5")
        self.assertIsNone(port_plan(outputs, "DP", 1))

    def test_camera_one_uses_hdmi_when_that_port_is_connected(self):
        outputs = parse_xrandr(CAPTURE_ON)
        self.assertEqual(laptop_feed_slot(0, outputs), ("HDMI", 0))
        self.assertEqual(laptop_feed_slot(1, outputs), ("DP", 0))

    def test_camera_one_uses_a_free_displayport_when_hdmi_is_missing(self):
        text = THIS_PC + """\
DP-5 connected 1920x1080+2560+0 (normal left inverted right x axis y axis)
   1920x1080     60.00*+
"""
        outputs = parse_xrandr(text)
        self.assertEqual(laptop_feed_slot(0, outputs), ("DP", 0))
        self.assertEqual(port_plan(outputs, "DP", 0)[1], "DP-5")
        self.assertEqual(laptop_feed_slot(1, outputs), ("DP", 1))

    def test_two_free_displayports_split_between_camera_one_and_two(self):
        text = THIS_PC + """\
DP-1 connected (normal left inverted right x axis y axis)
   1920x1080     60.00 +
DP-2 connected (normal left inverted right x axis y axis)
   1920x1080     60.00 +
"""
        outputs = parse_xrandr(text)
        self.assertEqual(laptop_feed_slot(0, outputs), ("DP", 0))
        self.assertEqual(laptop_feed_slot(1, outputs), ("DP", 1))
        self.assertEqual(port_plan(outputs, "DP", 0)[1], "DP-1")
        self.assertEqual(port_plan(outputs, "DP", 1)[1], "DP-2")
        self.assertIsNone(port_plan(outputs, "DP", 2))

    def test_the_second_free_displayport_is_camera_three(self):
        text = THIS_PC + """\
DP-1 connected (normal left inverted right x axis y axis)
   1920x1080     60.00 +
DP-2 connected (normal left inverted right x axis y axis)
   1920x1080     60.00 +
"""
        outputs = parse_xrandr(text)
        self.assertEqual(port_plan(outputs, "DP", 0)[1], "DP-1")
        self.assertEqual(port_plan(outputs, "DP", 1), ("enable", "DP-2", "1920x1080", "DP-0"))
        self.assertIsNone(port_plan(outputs, "DP", 2))


class HdmiFrameTest(unittest.TestCase):
    def test_widescreen_camera_fills_1080p(self):
        frame = np.full((360, 640, 3), 40, np.uint8)
        out = frame_for_output(frame, 1920, 1080)
        self.assertEqual(out.shape, (1080, 1920, 3))
        self.assertTrue(np.all(out == 40))

    def test_taller_camera_keeps_black_bars_instead_of_cropping(self):
        frame = np.full((480, 640, 3), 90, np.uint8)
        out = frame_for_output(frame, 1920, 1080)
        self.assertEqual(out.shape, (1080, 1920, 3))
        self.assertEqual(int(out[0, 0, 0]), 0)
        self.assertEqual(int(out[540, 960, 0]), 90)


if __name__ == "__main__":
    unittest.main()
