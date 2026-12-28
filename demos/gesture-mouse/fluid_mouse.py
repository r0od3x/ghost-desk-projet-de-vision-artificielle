"""A calmer hand cursor. Same outputs as mouse_gestures.HandMouse, so both can be compared.

What differs from HandMouse
- the palm moves the cursor, the fingers only click, so a pinch does not shift the aim;
- any relaxed hand moves the cursor. A closed fist lifts it, as one lifts a mouse;
- motion is relative with acceleration, like a trackpad;
- the smoothing follows the speed (One Euro filter, Casiez et al., CHI 2012);
- a tracking loss shorter than GRACE seconds is ignored, even during a drag;
- scrolling is continuous (scroll_delta, in wheel notches) and glides after release.
"""

import math
from collections import deque

import numpy as np

from mouse_gestures import HEIGHT, V_POSE, WIDTH, extensions


class OneEuro:
    """Low cutoff at rest to remove tremor, high cutoff in motion to remove lag."""

    def __init__(self, min_cutoff=1.0, beta=20.0, d_cutoff=1.5):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.value = self.raw = None
        self.slope = 0.0

    @staticmethod
    def alpha(cutoff, dt):
        return 1 / (1 + 1 / (2 * math.pi * cutoff * dt))

    def update(self, value, dt):
        value = np.asarray(value, dtype=float)
        if self.value is None:
            self.value, self.raw, self.slope = value, value, np.zeros_like(value)
            return value
        self.slope = self.slope + self.alpha(self.d_cutoff, dt) * ((value - self.raw) / dt - self.slope)
        self.raw = value
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(self.slope)
        self.value = self.value + self.alpha(cutoff, dt) * (value - self.value)
        return self.value


def folded(coords, base, tip, limit=1.15):
    """The fingertip is back near its knuckle."""
    wrist = coords[0]
    return np.linalg.norm(coords[tip] - wrist) < limit * np.linalg.norm(coords[base] - wrist)


class Glide:
    """Cursor positions between two camera images.

    The camera gives 30 positions per second and the screen shows 60 or more. The shown
    cursor is a critically damped spring that aims slightly ahead of the last position.
    """

    STIFF = 60.0    # higher follows faster and shows more of the 30 Hz steps (1/s)
    AHEAD = 0.05    # furthest guess (s)

    def __init__(self, point):
        self.jump(point, None)

    def jump(self, point, now):
        self.shown = np.array(point, dtype=float)
        self.speed = np.zeros(2)
        self.now = now

    def update(self, mouse, now):
        if self.now is None:
            self.jump(mouse.point, now)
        aim = mouse.point
        if mouse.last is not None:
            aim = aim + mouse.velocity * min(max(0.0, now - mouse.last) + 0.5 * self.AHEAD, self.AHEAD)
        dt, self.now = min(0.1, max(0.0, now - self.now)), now
        # exact solution of the spring over dt, so the result does not depend on the frame rate
        gap, k = self.shown - aim, math.exp(-self.STIFF * dt)
        push = (self.speed + self.STIFF * gap) * dt
        self.shown = np.clip(aim + (gap + push) * k, [0, 0], [WIDTH - 1, HEIGHT - 1])
        self.speed = (self.speed - self.STIFF * push) * k
        return self.shown.copy()


class FluidMouse:
    name = "Fluide"
    GRACE = 0.20           # tracking loss that is ignored (s)
    PRESS = 0.05           # pinch confirmation (s)
    PRESS_CLOSED = 0.15    # same with the other fingers folded, which may be a fist closing (s)
    AGAIN = 0.6            # a second click this soon lands on the first one (s)
    REWIND = 0.08          # a click lands where the cursor was before the pinch (s)
    STICK = 14             # hand travel before a pinch becomes a drag (canvas px)
    hold_scroll = 0.15     # V confirmation (s)
    SLOW, FAST = 550, 1400  # canvas px per frame height, for precise and for quick moves
    speed = 1.0            # personal setting, + and - in the demo

    def __init__(self):
        self.point = np.array([WIDTH / 2, HEIGHT / 2], dtype=float)
        self.filter = OneEuro()
        self.trail = deque(maxlen=12)
        self.last = self.clicked = None
        self.cancel()

    def cancel(self):
        event = "cancel" if self.last is not None and (self.pressed or self.right_pressed or self.scrolling) else None
        self.armed = self.pressed = self.right_pressed = self.scrolling = self.fist = self.palm_open = False
        self.since = self.candidate = self.last = self.palm = self.pressed_at = self.lost_v = None
        self.travel, self.velocity = np.zeros(2), np.zeros(2)
        self.dragging = False
        self.scroll_delta = self.scroll_speed = 0.0
        self.scroll_hint = ""
        self.filter.reset()
        self.trail.clear()
        return self.point.copy(), event

    def move(self, step, elapsed):
        self.velocity = step / elapsed
        self.point = np.clip(self.point + step, [0, 0], [WIDTH - 1, HEIGHT - 1])

    def glide(self, elapsed):
        """What is left of the scrolling speed after the V is released."""
        self.scroll_delta = self.scroll_speed * elapsed
        self.scroll_speed *= math.exp(-elapsed / 0.35)
        if abs(self.scroll_speed) < 0.5:
            self.scroll_speed = 0.0

    def update(self, hand, now, aspect, *, pose=None):
        """Return the cursor position and at most one edge. Read scroll_delta after each call."""
        self.scroll_delta = 0.0
        self.velocity = np.zeros(2)     # px/s, set again below when the cursor moves
        coords = scale = None
        if hand is not None:
            coords = np.array([(p.x * aspect, p.y) for p in hand])
            scale = np.linalg.norm(coords[5] - coords[17])
            if not np.all(np.isfinite(coords)) or scale < 0.04:
                hand = None
        gap = None if self.last is None else now - self.last
        if gap is not None and (gap < 0 or gap > 0.3):
            return self.cancel()
        if gap is not None and gap < 0.002:     # two frames in one clock tick
            return self.point.copy(), None
        if hand is None:
            if gap is None or gap > self.GRACE:
                return self.cancel()
            self.palm = None          # resume from wherever the hand comes back
            return self.point.copy(), None

        elapsed = gap or 0.033
        self.last = now
        index_gap = np.linalg.norm(coords[4] - coords[8]) / scale
        middle_gap = np.linalg.norm(coords[4] - coords[12]) / scale
        bent = [folded(coords, i, i + 3) for i in (5, 9, 13, 17)]
        self.fist = all(bent)
        if pose is None:
            stretched = extensions(coords)
            left = index_gap < 0.3 and not self.fist
            right = middle_gap < 0.3 and index_gap > 0.5 and not self.fist
            is_scroll = stretched == V_POSE and index_gap > 0.3 and middle_gap > 0.3
            release_left, release_right = index_gap > 0.45, middle_gap > 0.45
            self.palm_open = all(stretched) and index_gap > 0.5 and middle_gap > 0.5
            at_rest = index_gap > 0.42 and not self.fist
        else:
            left, right, is_scroll = (pose == name and not self.fist for name in ("left", "right", "scroll"))
            release_left, release_right = not left, not right
            self.palm_open = at_rest = pose == "open" and not self.fist

        # Hand motion, smoothed, in frame heights. After an interruption there is no jump.
        raw = coords[[0, 5, 9, 13, 17]].mean(axis=0)
        if self.palm is None:
            self.filter.reset()
        palm = self.filter.update(raw, elapsed)
        delta = np.zeros(2) if self.palm is None else palm - self.palm
        self.palm = palm.copy()
        speed = np.linalg.norm(delta) / elapsed
        k = min(1.0, max(0.0, (speed - 0.1) / 1.1))
        step = self.speed * delta * (self.SLOW + (self.FAST - self.SLOW) * k * k * (3 - 2 * k))

        if self.pressed:
            if self.fist and now - self.pressed_at < 0.15:
                last, point = self.last, self.point.copy()
                self.cancel()         # the hand was closing into a fist, not pinching
                self.last, self.palm = last, palm.copy()
                self.fist = True
                return point, "cancel"
            self.travel += step
            if self.dragging:
                self.move(step, elapsed)
            elif np.linalg.norm(self.travel) > self.STICK:
                self.dragging = True
            if release_left:
                moved = self.dragging
                self.pressed = self.dragging = False
                self.trail.clear()
                self.clicked = None if moved else (now, self.point.copy())
                return self.point.copy(), "up"
            return self.point.copy(), None

        if self.right_pressed:
            if release_right:
                self.right_pressed = False
                return self.point.copy(), "right_up"
            return self.point.copy(), None

        if self.scrolling:
            if is_scroll:
                self.lost_v = None
                self.scroll_delta = delta[1] / 0.028
                blend = 1 - math.exp(-elapsed / 0.08)
                self.scroll_speed += blend * (self.scroll_delta / elapsed - self.scroll_speed)
                self.scroll_hint = "V actif : montez ou descendez"
                return self.point.copy(), None
            if self.lost_v is None:
                self.lost_v = now
            if now - self.lost_v < 0.10 and not left:
                return self.point.copy(), None
            self.scrolling, self.lost_v, self.armed = False, None, False
        elif self.scroll_speed:
            if left or right or self.fist or is_scroll:
                self.scroll_speed = 0.0   # a gesture stops the glide at once
            else:
                self.glide(elapsed)

        if self.fist:
            self.armed = False        # opening the fist must not click either
        elif at_rest:
            self.armed = True
        candidate = None
        if self.armed:
            candidate = "left" if left else "right" if right else "scroll" if is_scroll else None
        self.scroll_hint = ("Gardez le V" if candidate == "scroll" else
                            "Poing : curseur leve, replacez la main" if self.fist else
                            "Index et majeur en V pour defiler")
        if candidate is None:
            self.since = self.candidate = None
            if not self.fist:
                self.move(step, elapsed)
            self.trail.append((now, self.point.copy()))
            return self.point.copy(), None
        if candidate != self.candidate:
            self.candidate, self.since = candidate, now
            if candidate != "scroll":
                if (candidate == "left" and self.clicked is not None and now - self.clicked[0] < self.AGAIN
                        and np.linalg.norm(self.clicked[1] - self.point) < 30):
                    self.point = self.clicked[1].copy()
                    self.trail.clear()
                past = [p for t, p in self.trail if t <= now - self.REWIND]
                if past and np.linalg.norm(past[-1] - self.point) < 60:
                    self.point = past[-1].copy()
        hold = (self.hold_scroll if candidate == "scroll" else
                self.PRESS_CLOSED if candidate == "left" and any(bent[1:]) else self.PRESS)
        if now - self.since < hold - 1e-9:
            return self.point.copy(), None
        self.since = self.candidate = None
        self.armed = False
        if candidate == "scroll":
            self.scrolling, self.scroll_speed, self.lost_v = True, 0.0, None
            return self.point.copy(), None
        self.travel = np.zeros(2)
        self.pressed_at = now
        if candidate == "right":
            self.right_pressed = True
            return self.point.copy(), "right_down"
        self.pressed = True
        return self.point.copy(), "down"
