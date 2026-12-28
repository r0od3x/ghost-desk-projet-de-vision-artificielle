"""A one-hand alphabet inspired by American Sign Language, read from the 21 hand points.

Easy ASL letters are kept. J M N P Q T U X Z, which ask for precise fists, crossed fingers or
movements, are replaced by plain shapes that recall the letter:
  M, N  three or two fingers pointing down     Q  index pointing down
  T     thumb up                               U  index and little finger up
  X     flat hand pointing sideways            J  little finger pointing sideways
  Z     thumb, index and middle finger         P  flat hand hanging down
  R     two fingers up, crossed or not
Two more signs: open hand for a space, thumb down to delete.

asl_points.npz holds hand points only, no image. It is shared under CC BY-SA 4.0. Sources:
- ASLNow!, sid220/asl-now-fingerspelling, MIT licence;
- ASL Static Landmarks v1, Siruyy/asl-static-landmarks-v1, CC BY 4.0
  (raw points recovered from the published normalised columns);
- HaGRID, Kapitanov et al., CC BY-SA 4.0 (points computed here with MediaPipe).
"""

import math
from collections import deque
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name("asl_points.npz")
PERSONAL = Path(__file__).parent / "results" / "asl_personnel.npz"   # stays on this computer
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SIGNS = [*ALPHABET, "ESPACE", "EFFACER"]
# new sign: signs it is made from, turned by this angle
TURNED = {"J": ("I", 90), "X": ("B", 90), "Q": ("D", 180), "N": ("VR", 180), "M": ("W", 180), "P": ("B", 180)}
PALM = [0, 5, 9, 13, 17]
PAIRS = np.array([(a, b) for a in (4, 8, 12, 16, 20) for b in (4, 8, 12, 16, 20) if a < b]
                 + [(4, b) for b in (5, 6, 9, 10, 13, 14, 17, 18)]
                 + [(8, 5), (12, 9), (16, 13), (20, 17), (8, 11)])


def points(hand, aspect):
    """Points centred on the palm, in palm units. None if the hand is not usable."""
    if hand is None or len(hand) != 21:
        return None
    xyz = np.array([(p.x * aspect, p.y, getattr(p, "z", 0.0) * aspect) for p in hand], dtype=float)
    return normalise(xyz[None])[0] if np.isfinite(xyz).all() and size(xyz[None])[0] > 0.04 else None


def size(xyz):
    return (np.linalg.norm(xyz[:, 9] - xyz[:, 0], axis=1) + np.linalg.norm(xyz[:, 5] - xyz[:, 17], axis=1)) / 2


def normalise(xyz):
    return (xyz - xyz[:, PALM].mean(axis=1, keepdims=True)) / size(xyz)[:, None, None]


def describe(xyz):
    xyz = normalise(xyz)
    gaps = np.linalg.norm(xyz[:, PAIRS[:, 0]] - xyz[:, PAIRS[:, 1]], axis=2)
    return np.concatenate((xyz.reshape(len(xyz), -1), gaps), axis=1)


def vary(xyz, rng):
    """The same signs with the other hand, slightly turned, tilted, stretched and noisy."""
    xyz = xyz.copy()
    n = len(xyz)
    xyz[..., 1] *= rng.uniform(0.83, 1.25, (n, 1))      # the camera shape is not always recorded
    xyz[rng.random(n) < 0.5, :, 0] *= -1
    for axis, spread in ((1, 0.17), (2, 0.15)):
        angle = rng.normal(0, spread, (n, 1))
        a, b = xyz[..., 0].copy(), xyz[..., axis].copy()
        xyz[..., 0] = np.cos(angle) * a - np.sin(angle) * b
        xyz[..., axis] = np.sin(angle) * a + np.cos(angle) * b
    return xyz + rng.normal(0, 0.02, xyz.shape) * size(xyz)[:, None, None]


def turn(xyz, degrees):
    """Turn hands in the image, one angle per hand."""
    a = np.radians(degrees)[:, None]
    out = xyz.copy()
    out[..., 0] = np.cos(a) * xyz[..., 0] - np.sin(a) * xyz[..., 1]
    out[..., 1] = np.sin(a) * xyz[..., 0] + np.cos(a) * xyz[..., 1]
    return out


def lesson(xyz, labels, sign, count, rng):
    """`count` examples of one sign. Pointing sideways or down is made by turning known hands."""
    source, angle = TURNED.get(sign, (sign, 0))
    names = [sign] if angle == 0 else list(source)
    pool = xyz[np.isin(labels, [SIGNS.index(name) for name in names])]
    hands = pool[rng.integers(len(pool), size=count)]
    if angle:
        hands = turn(hands, angle + rng.normal(0, 14, count))
        back = rng.random(count) < 0.5          # seen from the back of the hand
        hands[back] *= [-1, 1, -1]
    return vary(hands, rng)


class LetterModel:
    """Trained at start in a few seconds, and again whenever the user corrects a letter."""

    def __init__(self, personal=(), count=700, data=None):
        from sklearn.neural_network import MLPClassifier
        if data is None:
            with np.load(DATA, allow_pickle=False) as stored:
                data = stored["points"].astype(float), stored["labels"].astype(int)
        rng = np.random.default_rng(0)
        sets = [lesson(*data, sign, count, rng) for sign in SIGNS]
        names = [np.full(count, i) for i in range(len(SIGNS))]
        for letter, samples in personal:
            samples = np.asarray(samples, dtype=float)
            sets.append(vary(samples[rng.integers(len(samples), size=count // 2)], rng))
            names.append(np.full(count // 2, SIGNS.index(letter)))
        x, y = describe(np.concatenate(sets)), np.concatenate(names)
        self.mean, self.std = x.mean(axis=0), x.std(axis=0) + 1e-6
        self.net = MLPClassifier((128,), alpha=0.05, max_iter=14, batch_size=128,
                                 learning_rate_init=2e-3, random_state=0)
        import warnings
        from threadpoolctl import threadpool_limits
        # One thread is twice as fast as all of them on such a small network.
        with threadpool_limits(1), warnings.catch_warnings():
            warnings.simplefilter("ignore")     # it stops after 14 passes on purpose
            self.net.fit((x - self.mean) / self.std, y)

    def __call__(self, xyz):
        """One probability per sign of SIGNS."""
        return self.net.predict_proba((describe(xyz[None]) - self.mean) / self.std)[0]


def load_personal(path=PERSONAL):
    if not path.exists():
        return []
    with np.load(path, allow_pickle=False) as data:
        return latest([(str(name), samples) for name, samples in zip(data["letters"], data["points"])])


def latest(personal, each=3):
    """The last few corrections of each letter, so that one letter cannot crowd out the others."""
    kept = []
    for letter, samples in reversed(personal):
        if sum(name == letter for name, _ in kept) < each:
            kept.append((letter, samples))
    return kept[::-1]


def save_personal(personal, path=PERSONAL):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, letters=np.array([name for name, _ in personal]),
                        points=np.array([samples for _, samples in personal]))


class Speller:
    """Turns signs into keys. A sign counts once it is held still."""

    HOLD = 0.6          # s
    SURE = 0.55         # mean probability of the letter
    AGAIN = 0.25        # thumb kept down: one more deletion each (s), after WORD
    WORD = 1.0          # open hand kept this much longer: accept the proposed word (s)
    STILL = 1.2         # palm units per second

    def __init__(self):
        self.track = deque()        # (time, palm position in palm units)
        self.reset()

    def reset(self):
        self.track.clear()
        self.mean = None
        self.sign = self.since = self.used = self.used_at = self.word_at = self.erase_at = self.last = None
        self.progress = 0.0
        self.guesses = []

    def ignore(self, sign):
        """The hand is still in this shape for another reason: wait for a different sign."""
        self.reset()
        self.used = sign

    def update(self, xyz, place, probabilities, now):
        """Return a sign of SIGNS, "MOT" or None."""
        if xyz is None:
            if self.last is not None and now - self.last > 0.25:
                self.reset()
            return None
        elapsed = 0.033 if self.last is None else max(1e-3, now - self.last)
        self.last = now
        self.track.append((now, np.asarray(place, dtype=float)))
        while now - self.track[0][0] > 0.5:
            self.track.popleft()
        if probabilities is None:
            return None
        blend = 1 - math.exp(-elapsed / 0.12)
        self.mean = probabilities if self.mean is None else self.mean + blend * (probabilities - self.mean)
        best = np.argsort(-self.mean)[:3]
        self.guesses = [(SIGNS[i], float(self.mean[i])) for i in best]

        sign = self.guesses[0][0] if self.guesses[0][1] >= self.SURE else None
        if sign != "ESPACE":
            self.word_at = None
        elif self.word_at is not None and now >= self.word_at:
            self.word_at = None
            return "MOT"
        if sign != "EFFACER":
            self.erase_at = None
        elif self.erase_at is not None and now >= self.erase_at:
            self.erase_at = now + self.AGAIN
            return "EFFACER"
        if self.used is not None and sign is not None:
            slid = self.used_at is not None and abs(self.track[-1][1][0] - self.used_at[0]) > 0.8     # double letters slide sideways
            if sign != self.used or slid:
                self.used = None
        if sign != self.sign or sign is None or sign == self.used or self.speed(now) > self.STILL:
            self.sign, self.since, self.progress = sign, now, 0.0
            return None
        self.progress = min(1.0, (now - self.since) / self.HOLD)
        if self.progress < 1:
            return None
        self.used, self.used_at, self.progress = sign, self.track[-1][1], 0.0
        if sign == "ESPACE":
            self.word_at = now + self.WORD
        elif sign == "EFFACER":
            self.erase_at = now + self.WORD
        return sign

    def speed(self, now):
        old = next((item for item in self.track if now - item[0] <= 0.2), None)
        if old is None or now - old[0] < 0.05:
            return 0.0
        return float(np.linalg.norm(self.track[-1][1] - old[1]) / (now - old[0]))
