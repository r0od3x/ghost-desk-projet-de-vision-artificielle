"""Follow one hand when two are visible, and notice two open hands."""

import numpy as np

from mouse_gestures import extensions

PALM = [0, 5, 9, 13, 17]


def open_palm(coords):
    """Four fingers straight and the thumb away from them."""
    width = np.linalg.norm(coords[5] - coords[17])
    length = np.linalg.norm(coords[9] - coords[0])
    thumb = min(np.linalg.norm(coords[4] - coords[5]), np.linalg.norm(coords[4] - coords[8]))
    return all(extensions(coords)) and thumb > 0.38 * (width + length) / 2


class HandPair:
    HOLD = 0.5      # both hands open (s)
    GAP = 0.2       # images without the second hand that are forgiven (s)

    def __init__(self):
        self.place = self.seen = None       # the hand that is followed
        self.since = self.both_at = None
        self.fired = False
        self.progress = 0.0

    def update(self, hands, aspect, now):
        """Return (hand to follow, two open hands are shown, switch now)."""
        found = []
        for hand in hands:
            coords = np.array([(p.x * aspect, p.y) for p in hand])
            size = np.linalg.norm(coords[9] - coords[0]) + np.linalg.norm(coords[5] - coords[17])
            if not np.isfinite(coords).all() or size < 0.08:
                continue
            center = coords[PALM].mean(axis=0)
            if all(np.linalg.norm(center - other[1]) > 0.35 * size for other in found):     # same hand twice
                found.append((hand, center, size, coords))
        if self.seen is not None and now - self.seen > 0.5:
            self.place = None
        hand = None
        if found:
            if self.place is None:
                chosen = max(found, key=lambda item: item[2])
            else:
                chosen = min(found, key=lambda item: np.linalg.norm(item[1] - self.place))
            hand, self.place, self.seen = chosen[0], chosen[1], now

        if len(found) == 2 and all(open_palm(item[3]) for item in found):
            self.both_at = now
            if self.since is None:
                self.since = now
        elif self.both_at is not None and now - self.both_at > self.GAP:
            self.since, self.both_at, self.fired = None, None, False
        shown = self.since is not None
        self.progress = min(1.0, (now - self.since) / self.HOLD) if shown and not self.fired else 0.0
        switch = shown and not self.fired and self.both_at == now and self.progress >= 1
        if switch:
            self.fired = True
        return hand, shown, switch
