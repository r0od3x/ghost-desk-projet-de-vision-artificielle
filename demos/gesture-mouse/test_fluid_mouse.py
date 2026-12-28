import unittest

import numpy as np

from demo_replay import OPEN, PINCH, VICTORY, Point
from fluid_mouse import FluidMouse, Glide
from fluid_windows import FluidPointer
from latest_camera import HandStream, LatestCamera
from target_test import Series

FIST = OPEN.copy()
for knuckle in (5, 9, 13, 17):
    out = (OPEN[knuckle] - OPEN[0]) / np.linalg.norm(OPEN[knuckle] - OPEN[0])
    FIST[knuckle + 1:knuckle + 4] = [OPEN[knuckle] + out * d for d in (14, 4, -14)]
FIST[1:5] = [(2, 108), (-6, 90), (4, 76), (20, 72)]
RELAXED = OPEN.copy()       # half-bent fingers, thumb near the index: the original cursor freezes
for knuckle in (5, 9, 13, 17):
    for joint, k in ((1, .95), (2, .85), (3, .8)):
        RELAXED[knuckle + joint] = OPEN[knuckle] + (OPEN[knuckle + joint] - OPEN[knuckle]) * k
RELAXED[1:5] = [(-1, 106), (-14, 80), (-19, 54), (-14, 34)]


class Hand:
    """Plays a hand at 30 Hz on a cursor and records its events."""

    def __init__(self, mouse=None):
        self.mouse = mouse or FluidMouse()
        self.shape, self.at, self.now = OPEN.copy(), np.array([300., 250.]), 0.0
        self.events, self.scrolled = [], 0.0

    def play(self, seconds, shape=None, move=(0, 0), lost=False):
        frames = max(1, round(seconds * 30))
        start, origin = self.shape, self.at
        for i in range(1, frames + 1):
            self.now += 1 / 30
            if shape is not None:
                self.shape = start + min(1, i / 4) * (shape - start)
            self.at = origin + np.array(move) * i / frames
            points = None if lost else [Point(*p) for p in (self.shape + self.at) / (640, 480)]
            point, event = self.mouse.update(points, self.now, 4 / 3)
            self.scrolled += self.mouse.scroll_delta
            if event:
                self.events.append(event)
        return point.copy()


class FluidMouseTests(unittest.TestCase):
    def setUp(self):
        self.hand = Hand()
        self.start = self.hand.play(0.5)

    def test_pinch_clicks_where_the_cursor_was(self):
        self.hand.play(0.3, PINCH)
        end = self.hand.play(0.3, OPEN)
        self.assertEqual(self.hand.events, ["down", "up"])
        self.assertLess(np.linalg.norm(end - self.start), 4)

    def test_relaxed_hand_moves_the_cursor(self):
        self.hand.play(0.3, RELAXED)
        before = self.hand.mouse.point.copy()
        self.assertGreater(self.hand.play(0.6, move=(80, 0))[0] - before[0], 60)
        self.assertEqual(self.hand.events, [])

    def test_quick_motion_goes_further_than_slow_motion(self):
        slow = self.hand.play(3, move=(60, 0))[0] - self.start[0]
        other = Hand()
        start = other.play(0.5)
        other.play(0.15, move=(60, 0))
        self.assertGreater(other.play(0.4)[0] - start[0], 1.4 * slow)

    def test_fist_lifts_the_cursor_and_never_clicks(self):
        before = self.hand.play(0.4, FIST)
        after = self.hand.play(0.5, move=(-150, 60))
        np.testing.assert_allclose(before, after)
        self.hand.play(0.4, OPEN)
        self.assertEqual(self.hand.events, [])
        self.hand.play(0.3, PINCH)
        self.assertEqual(self.hand.events, ["down"])

    def test_drag_survives_a_short_loss_but_not_a_long_one(self):
        self.hand.play(0.3, PINCH)
        self.hand.play(0.4, move=(60, 0))
        before = self.hand.mouse.point.copy()
        self.hand.play(0.13, lost=True, move=(40, 0))
        resumed = self.hand.play(1 / 30)
        self.assertLess(np.linalg.norm(resumed - before), 5)     # no jump
        self.assertGreater(self.hand.play(0.4, move=(60, 0))[0], before[0] + 30)
        self.assertEqual(self.hand.events, ["down"])
        self.hand.play(0.4, lost=True)
        self.assertEqual(self.hand.events, ["down", "cancel"])

    def test_two_frames_in_one_clock_tick_keep_the_drag(self):
        self.hand.play(0.3, PINCH)
        points = [Point(*p) for p in (self.hand.shape + self.hand.at) / (640, 480)]
        self.assertIsNone(self.hand.mouse.update(points, self.hand.now, 4 / 3)[1])
        self.assertTrue(self.hand.mouse.pressed)

    def test_double_click_lands_twice_on_the_same_point(self):
        points = []
        for _ in range(2):
            self.hand.play(0.2, PINCH, move=(4, 3))
            points.append(self.hand.mouse.point.copy())
            self.hand.play(0.15, OPEN, move=(3, 3))
        self.assertEqual(self.hand.events, ["down", "up"] * 2)
        np.testing.assert_allclose(points[0], points[1])

    def test_scroll_is_continuous_then_glides_and_stops(self):
        self.hand.play(0.4, VICTORY)
        self.assertTrue(self.hand.mouse.scrolling)
        fixed = self.hand.mouse.point.copy()
        self.hand.play(0.4, move=(0, 80))
        np.testing.assert_allclose(self.hand.mouse.point, fixed)
        held = self.hand.scrolled
        self.assertGreater(held, 2)
        self.hand.play(0.6, OPEN)
        self.assertGreater(self.hand.scrolled, held + 0.3)
        self.hand.play(3)
        self.assertEqual(self.hand.mouse.scroll_speed, 0)
        self.assertEqual(self.hand.events, [])

    def test_learned_pose_can_drive_it(self):
        mouse, open_hand = FluidMouse(), [Point(*p) for p in (OPEN + 250) / (640, 480)]
        events = [mouse.update(open_hand, i / 30, 4 / 3, pose="left" if 5 < i < 12 else "open")[1] for i in range(20)]
        self.assertEqual([e for e in events if e], ["down", "up"])


class GlideTests(unittest.TestCase):
    def test_moves_between_images_and_settles_on_the_cursor(self):
        hand = Hand()
        hand.play(0.5)
        glide, shown, steps = Glide(hand.mouse.point), [], []
        for _ in range(12):
            hand.play(1 / 30, move=(9, 0))
            steps.append(hand.mouse.point[0])
            shown += [glide.update(hand.mouse, hand.now + i / 120)[0] for i in range(4)]
        self.assertTrue(np.all(np.diff(shown[4:]) > 0))
        self.assertLess(np.ptp(np.diff(shown[16:])), 0.5 * np.diff(steps).max())
        for i in range(60):
            hand.play(1 / 30)
            end = glide.update(hand.mouse, hand.now)
        np.testing.assert_allclose(end, hand.mouse.point, atol=0.5)

    def test_result_does_not_depend_on_the_screen_rate(self):
        ends = []
        for n in (1, 20):
            mouse = FluidMouse()
            glide = Glide(mouse.point)
            glide.update(mouse, 0)
            mouse.point = mouse.point + 100
            for i in range(n):
                end = glide.update(mouse, 0.05 * (i + 1) / n)
            ends.append(end)
        np.testing.assert_allclose(*ends)


class FakeOutput:
    def __init__(self):
        self.at, self.sent = np.array([500, 400]), []

    def position(self):
        return self.at.copy()

    def to_screen(self, point):
        return np.rint(point * 2).astype(int)

    def to_canvas(self, position):
        return position / 2

    def move(self, position):
        self.at = np.array(position)

    def button(self, event):
        self.sent.append(event)

    def wheel(self, amount):
        self.sent.append(amount)


class FluidPointerTests(unittest.TestCase):
    def setUp(self):
        self.out = FakeOutput()
        self.pointer = FluidPointer(self.out)
        self.hand = Hand()

    def play(self, seconds, *args, **kw):
        for i in range(max(1, round(seconds * 30))):
            self.hand.events.clear()
            point = self.hand.play(1 / 30, *args, **kw)
            event = self.hand.events[0] if self.hand.events else None
            self.pointer.update(self.hand.mouse, not kw.get("lost"), point, event, self.hand.now)
            for part in (0.01, 0.02):
                self.pointer.glide(self.hand.mouse, self.hand.now + part)

    def pinch(self):
        # play() blends a shape over 4 frames; here every frame is its own call
        self.hand.shape = PINCH.copy()
        self.play(0.3)

    def test_nothing_reaches_windows_before_the_open_palm(self):
        self.pinch()
        self.assertEqual(self.out.sent, [])
        np.testing.assert_array_equal(self.out.at, [500, 400])
        self.hand.shape = OPEN.copy()
        self.play(0.6)
        self.assertFalse(self.pointer.active)
        self.play(0.6)
        self.assertTrue(self.pointer.active)
        self.assertLess(np.max(np.abs(self.out.at - [500, 400])), 5)     # no jump
        self.pinch()
        self.assertEqual(self.out.sent, ["down"])

    def test_every_pause_releases_the_button(self):
        for reason in ("away", "real mouse", "F8"):
            with self.subTest(reason):
                self.setUp()
                self.play(1.3)
                self.pinch()
                if reason == "away":
                    self.play(2, lost=True)
                elif reason == "real mouse":
                    self.out.at = self.out.at + 200
                    self.play(0.1)
                else:
                    self.pointer.pause()
                self.assertEqual(self.out.sent, ["down", "up"])
                self.assertFalse(self.pointer.active)

    def test_palm_still_open_after_a_pause_does_not_restart(self):
        self.play(1.3)
        self.pointer.pause()
        self.play(2)
        self.assertFalse(self.pointer.active)
        self.hand.shape = FIST.copy()
        self.play(0.2)
        self.hand.shape = OPEN.copy()
        self.play(1.3)
        self.assertTrue(self.pointer.active)


class ToolTests(unittest.TestCase):
    def test_series_counts_time_hits_and_misses(self):
        series = Series(((100, 100, 20), (300, 100, 20)))
        series.update((0, 0), None, 0)
        for t, x, event in ((1, 50, "down"), (1.1, 50, "up"), (2, 105, "down"), (2.1, 105, "up")):
            series.update((x, 100), event, t)
        self.assertEqual(series.rows, [(True, 2.1, 1)])
        series.update((0, 0), None, 23)
        self.assertEqual(series.summary(), {"reussies": 1, "cibles": 2, "temps_median": 2.1, "clics_rates": 1})
        self.assertIsNone(series.target)

    def test_camera_reader_reports_the_end_and_closes(self):
        class Source:
            left, released = 3, False
            def isOpened(self): return True
            def release(self): self.released = True
            def read(self):
                self.left -= 1
                return self.left >= 0, np.full((2, 2, 3), max(0, self.left), np.uint8)
        source = Source()
        camera = LatestCamera(source, timeout=1)
        frames = []
        while (result := camera.read())[0]:
            frames.append(int(result[1][0, 0, 0]))
        self.assertEqual(frames[-1], 0)     # the newest frame is never skipped
        self.assertEqual(frames, sorted(set(frames), reverse=True))
        camera.release()
        self.assertTrue(source.released)

    def test_hand_stream_reports_results_and_errors(self):
        class Source:
            left = 3
            def read(self):
                self.left -= 1
                return self.left >= 0, np.zeros((4, 8, 3), np.uint8)
        stream = HandStream(Source(), None, lambda tracker, frame, stamp: ["hand"])
        stream.thread.join(2)
        self.assertEqual(stream.poll()[1:3], (2.0, ["hand"]))
        self.assertIsNone(stream.poll())
        stream = HandStream(Source(), None, lambda *args: 1 / 0)
        stream.thread.join(2)
        self.assertIsInstance(stream.error, ZeroDivisionError)


if __name__ == "__main__":
    unittest.main()
