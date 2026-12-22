import sys
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from setup_speed import SetupSpeedSlider


class SetupSpeedTests(unittest.TestCase):
    def setUp(self):
        try:
            self.window = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.addCleanup(self.window.destroy)
        self.window.geometry("422x150+0+0")
        self.window.attributes("-alpha", 0)
        self.change = Mock(return_value=True)
        self.slider = SetupSpeedSlider(self.window, self.change, animate=False)
        self.slider.pack(fill="x")
        self.window.update()

    def test_drag_updates_limits_and_reset_returns_to_light(self):
        s = self.slider
        self.change.assert_not_called()
        self.assertEqual(s.percent, 25)
        s.event_generate("<Button-1>", x=s._x(0.25), y=s._y)
        for position in (0.50, 0.75, 1):
            s.event_generate("<B1-Motion>", x=s._x(position), y=s._y)
        s.event_generate("<ButtonRelease-1>", x=s._x(1), y=s._y)
        self.assertEqual([c.args[0] for c in self.change.call_args_list], [50, 75, 100])
        self.assertEqual(s.itemcget(s._name, "text"), "Ultra")
        self.assertEqual(s.itemcget(s._value, "text"), "100% CPU limit")
        # Blue at the start, purple at the end.
        r, g, b = s._fill.get(s._width - s._height, s._height // 2)
        self.assertGreater(b, r)
        self.assertGreater(r, g)
        x, y = s.coords(s._reset)
        s.event_generate("<Button-1>", x=int(x), y=int(y))
        self.assertEqual(s.percent, 25)
        self.assertEqual(s.itemcget(s._name, "text"), "Light")

    def test_windows_failure_retains_previous_selection(self):
        s = self.slider
        s.select(1)
        self.change.return_value = False
        s.select(3)
        self.assertEqual(s.percent, 50)
        self.assertEqual(s.position, 0.5)
        self.assertIn("unchanged", s.itemcget(s._name, "text"))
        self.assertEqual(s.itemcget(s._value, "text"), "50% CPU limit")

    def test_motion_controls_and_hidden_window_cancel_timer(self):
        s = self.slider
        s.toggle_motion()
        self.assertIsNotNone(s._timer)
        s.toggle_motion()
        self.assertIsNone(s._timer)
        s.toggle_motion()
        s.pack_forget()
        self.window.update()
        self.assertIsNone(s._timer)
        self.change.assert_not_called()

    def test_keyboard_steps_and_clamps(self):
        s = self.slider
        s.focus_force()
        self.window.update()
        for key, expected in (("Left", 25), ("Right", 50), ("End", 100), ("Up", 100), ("Home", 25)):
            s.event_generate(f"<KeyPress-{key}>")
            self.assertEqual(s.percent, expected)
