"""Hands-free Windows pointer. An open palm switches it on, no key to hold.

It pauses by itself when the hand leaves, when the real mouse moves and on F8.
Every exit path releases the mouse button.
"""

import ctypes
from ctypes import wintypes

import numpy as np

from fluid_mouse import Glide
from mouse_gestures import HEIGHT, WIDTH


class WindowsOutput:
    FLAGS = {"down": 0x02, "up": 0x04, "right_down": 0x08, "right_up": 0x10}

    def __init__(self):
        self.api = ctypes.windll.user32
        self.bounds = np.array([self.api.GetSystemMetrics(i) - 1 for i in (0, 1)])

    def held(self, code):
        return bool(self.api.GetAsyncKeyState(code) & 0x8000)

    def position(self):
        p = wintypes.POINT()
        self.api.GetCursorPos(ctypes.byref(p))
        return np.array([p.x, p.y])

    def to_screen(self, point):
        return np.rint(np.clip(point / [WIDTH - 1, HEIGHT - 1], 0, 1) * self.bounds).astype(int)

    def to_canvas(self, position):
        return np.clip(position / self.bounds, 0, 1) * [WIDTH - 1, HEIGHT - 1]

    def move(self, position):
        self.api.SetCursorPos(int(position[0]), int(position[1]))

    def button(self, event):
        self.api.mouse_event(self.FLAGS[event], 0, 0, 0, 0)

    def wheel(self, amount):
        self.api.mouse_event(0x800, 0, 0, amount, 0)


class FluidPointer:
    """Decides when hand events may reach Windows."""

    HOLD = 1.0      # open palm needed to switch on (s)
    AWAY = 1.5      # hand absent before switching off (s)
    NUDGE = 40      # real mouse movement that takes control back (screen px)

    def __init__(self, output):
        self.output = output
        self.active = False
        self.blocked = False    # after a pause, the palm must close or leave first
        self.since = self.seen = self.sent = None
        self.button = None
        self.wheel = 0.0
        self.smooth = Glide((0, 0))

    @property
    def progress(self):
        return 0.0 if self.since is None or self.seen is None else min(1.0, (self.seen - self.since) / self.HOLD)

    def pause(self):
        if self.button:
            button, self.button = self.button, None
            self.output.button(button)
        self.active, self.since, self.sent, self.wheel = False, None, None, 0.0
        self.blocked = True

    def start(self, mouse, now):
        """Take the real cursor from where it is."""
        self.active, self.since, self.seen = True, None, now
        mouse.point = self.output.to_canvas(self.output.position())
        self.sent = self.output.position()
        self.smooth.jump(mouse.point, now)

    def update(self, mouse, tracked, point, event, now):
        if tracked:
            self.seen = now
        if not self.active:
            away = np.inf if self.seen is None else now - self.seen
            if not tracked:
                if away > mouse.GRACE:
                    self.since = None
                if away > self.AWAY:
                    self.blocked = False
                return
            if not mouse.palm_open:
                self.since, self.blocked = None, False
                return
            if self.blocked:
                return
            if self.since is None:
                self.since = now
            if now - self.since >= self.HOLD:
                self.start(mouse, now)
            return
        if self.seen is None or now - self.seen > self.AWAY:
            return self.pause()
        if self.sent is not None and np.max(np.abs(self.output.position() - self.sent)) > self.NUDGE:
            return self.pause()
        if event == "cancel":
            if self.button:
                button, self.button = self.button, None
                self.output.button(button)
            return
        if event in ("down", "right_down", "up", "right_up"):
            self.smooth.jump(point, now)        # the button acts exactly where it was aimed
            self.place(point)
        if event in ("down", "right_down"):
            self.output.button(event)
            self.button = "up" if event == "down" else "right_up"
        elif event in ("up", "right_up") and self.button == event:
            self.button = None
            self.output.button(event)
        self.wheel -= mouse.scroll_delta * 120
        if abs(self.wheel) >= 20:
            amount = int(self.wheel)
            self.wheel -= amount
            self.output.wheel(amount)

    def glide(self, mouse, now):
        """Call as often as possible between two camera images."""
        if self.active and not (self.sent is not None
                                and np.max(np.abs(self.output.position() - self.sent)) > self.NUDGE):
            self.place(self.smooth.update(mouse, now))

    def place(self, point):
        position = self.output.to_screen(point)
        if self.sent is None or np.any(position != self.sent):
            self.output.move(position)
            self.sent = self.output.position()
