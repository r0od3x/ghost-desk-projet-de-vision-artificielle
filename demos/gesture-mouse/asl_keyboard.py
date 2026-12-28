"""Type with one-hand signs inspired by American Sign Language. The text is shared with the other keyboards."""

from collections import deque
from functools import lru_cache
from threading import Thread
from time import perf_counter

import cv2
import numpy as np

from asl_letters import (ALPHABET, DATA, PALM, SIGNS, LetterModel, Speller, latest, load_personal,
                         points, save_personal, size)
from hand_pair import HandPair
from mouse_scene import skeleton
from swipe_keyboard import text_mask

NAMES = {"ESPACE": "espace", "EFFACER": "effacer"}
INK, MUTED, ACCENT, YELLOW = (245, 240, 230), (170, 165, 158), (177, 228, 95), (65, 208, 255)
CELL = (68, 100)
CHART = (4, 408)     # 2 rows of 14 signs


def write(canvas, text, x, y, height=20, color=INK, center=False):
    if not text:
        return
    mask = text_mask(text, height)
    h, w = mask.shape
    if center:
        x, y = x - w // 2, y - h // 2
    area = canvas[max(0, y):y + h, max(0, x):x + w]
    area[mask[:area.shape[0], :area.shape[1]]] = color


@lru_cache(maxsize=1)
def examples():
    with np.load(DATA, allow_pickle=False) as data:
        return data["examples"].astype(float)


def draw_hand(canvas, xyz, center, unit, color=(150, 190, 235)):
    """A solid hand seen from the front, nearest fingers on top."""
    low, high = xyz[:, :2].min(axis=0), xyz[:, :2].max(axis=0)
    flat = np.rint((xyz[:, :2] - (low + high) / 2) * unit + center).astype(int)
    thick = max(3, round(0.23 * unit))
    dark = tuple(int(c * 0.35) for c in color)
    cv2.fillConvexPoly(canvas, cv2.convexHull(flat[PALM]), color, cv2.LINE_AA)
    cv2.polylines(canvas, [cv2.convexHull(flat[PALM])], True, color, thick, cv2.LINE_AA)
    for chain in sorted(((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)),
                        key=lambda c: -xyz[list(c)[1:], 2].mean()):
        line = [flat[list(chain)]]
        cv2.polylines(canvas, line, False, dark, thick + max(2, unit // 14), cv2.LINE_AA)
        cv2.polylines(canvas, line, False, color, thick, cv2.LINE_AA)


def cell(index):
    return CHART[0] + CELL[0] * (index % 14), CHART[1] + CELL[1] * (index // 14)


@lru_cache(maxsize=2)
def chart(left):
    canvas = np.full((620, 960, 3), (34, 27, 22), np.uint8)
    for i, sign in enumerate(SIGNS):
        x, y = cell(i)
        cv2.rectangle(canvas, (x + 2, y + 2), (x + CELL[0] - 2, y + CELL[1] - 2), (52, 42, 35), -1)
        xyz = examples()[i] * ([-1, 1, 1] if left else 1)
        span = np.ptp(xyz[:, :2], axis=0)
        unit = int(min(26, 56 / (span[0] + 0.3), 70 / (span[1] + 0.3)))
        draw_hand(canvas, xyz, (x + 35, y + 58), unit)
        write(canvas, NAMES.get(sign, sign), x + 7, y + 3, 12 if sign in NAMES else 17, YELLOW)
    return canvas


class AslKeyboard:
    """State without camera or window, so that it can be tested."""

    def __init__(self, board, model=None):
        self.board = board
        self.speller = Speller()
        self.personal = load_personal() if model is None else []
        self.recent = deque(maxlen=12)      # what a correction learns from
        self.model, self.worker, self.stale = model, None, False
        self.scale = None
        self.left = False
        self.proposed = None        # word that a longer open hand accepts
        self.message = "Copiez un signe du tableau et gardez-le immobile."
        if model is None:
            self.train()

    def train(self):
        """Learn in the background. The previous model keeps working meanwhile."""
        self.stale = False
        personal = list(self.personal)

        def work():
            self.model = LetterModel(personal)
        self.worker = Thread(target=work, daemon=True)
        self.worker.start()

    @property
    def learning(self):
        return self.worker is not None and self.worker.is_alive()

    def update(self, hand, aspect, now):
        if self.stale and not self.learning:
            self.train()
        xyz = points(hand, aspect)
        if xyz is None:
            self.speller.update(None, None, None, now)
            self.recent.clear()
            return None
        raw = np.array([(p.x * aspect, p.y, 0) for p in hand])
        now_size = size(raw[None])[0]
        self.scale = now_size if self.scale is None else self.scale + 0.1 * (now_size - self.scale)
        self.recent.append(xyz)
        key = self.speller.update(xyz, raw[PALM, :2].mean(axis=0) / self.scale,
                                  self.model(xyz) if self.model else None, now)
        sure = self.speller.guesses and self.speller.guesses[0]
        if sure and sure[0] in "BDLVW" and sure[1] > 0.8:
            self.left = bool(xyz[5, 0] > xyz[17, 0])
        board = self.board
        if key == "ESPACE":
            self.proposed = (board.text, board.suggestions[0]) if board.suggestions else None
            board.text += " "
            self.message = f"Espace. Gardez la main ouverte pour écrire : {self.proposed[1]}" if self.proposed else "Espace"
        elif key == "EFFACER":
            board.text = board.text[:-1]
            self.message = "Dernière lettre effacée"
        elif key == "MOT":
            if self.proposed:
                before, word = self.proposed
                board.text = before[:before.rfind(" ") + 1] + word + " "
                self.message = f"Mot complété : {word}"
            self.proposed = None
        elif key:
            board.text += key.lower()
            self.message = f"Lettre {key}"
        return key

    def teach(self, letter):
        """The hand shown right now is this letter."""
        if len(self.recent) < self.recent.maxlen:
            self.message = f"Montrez votre {letter} et appuyez sur la touche {letter} en gardant la pose."
            return False
        self.personal.append((letter, np.array(self.recent, dtype=np.float32)))
        self.personal = latest(self.personal)
        self.stale = True
        self.message = f"J'apprends votre {letter} (2 s environ)."
        return True


def draw(state, frame, hand):
    canvas = chart(state.left).copy()
    speller, board = state.speller, state.board
    write(canvas, "GhostDesk   /   Signes", 24, 8, 23)
    write(canvas, "Gardez un signe immobile. Main ouverte : espace, puis mot proposé si vous la gardez. Pouce en bas : effacer.",
          262, 13, 13, MUTED)
    write(canvas, board.text[-46:] + "|", 24, 42, 27)
    for i, word in enumerate(board.suggestions):
        write(canvas, f"{i + 1}   {word}", 24 + 210 * i, 84, 19, YELLOW)
    h, w = frame.shape[:2]
    view = cv2.resize(frame, (round(w * 262 / h), 262))
    skeleton(view, hand)
    view = view[:, :360]
    canvas[118:118 + view.shape[0], 24:24 + view.shape[1]] = view

    sign, ring = speller.sign, (510, 245)
    cv2.circle(canvas, ring, 92, (62, 51, 42), 10, cv2.LINE_AA)
    if speller.progress:
        cv2.ellipse(canvas, ring, (92, 92), -90, 0, 360 * speller.progress, ACCENT, 10, cv2.LINE_AA)
    if state.model is None:
        write(canvas, "Chargement...", *ring, 22, MUTED, True)
    elif hand is None:
        write(canvas, "Montrez", ring[0], ring[1] - 14, 22, MUTED, True)
        write(canvas, "une main", ring[0], ring[1] + 14, 22, MUTED, True)
    elif sign:
        done = sign == speller.used
        write(canvas, NAMES.get(sign, sign), *ring, 96 if len(sign) == 1 else 28, ACCENT if done else INK, True)
    else:
        write(canvas, "?", *ring, 80, MUTED, True)
    if hand is not None and speller.guesses:
        for i, (letter, chance) in enumerate(speller.guesses):
            y = 134 + 84 * i
            index = SIGNS.index(letter)
            cv2.rectangle(canvas, (640, y), (936, y + 76), (52, 42, 35), -1)
            xyz = examples()[index] * ([-1, 1, 1] if state.left else 1)
            draw_hand(canvas, xyz, (682, y + 38), 20)
            write(canvas, NAMES.get(letter, letter), 745, y + 38, 15 if letter in NAMES else 34, INK, True)
            cv2.rectangle(canvas, (785, y + 34), (920, y + 42), (70, 60, 50), -1)
            cv2.rectangle(canvas, (785, y + 34), (785 + int(135 * chance), y + 42), ACCENT if not i else MUTED, -1)
            if not i:
                x, top = cell(index)
                cv2.rectangle(canvas, (x + 2, top + 2), (x + CELL[0] - 2, top + CELL[1] - 2), ACCENT, 2)
    write(canvas, "J'apprends..." if state.learning and state.model else state.message, 24, 385, 15, ACCENT)
    write(canvas, "Mauvaise lettre ? Faites le signe et tapez la bonne sur le clavier.    Deux mains ouvertes : souris", 400, 385, 14, MUTED)
    return canvas


def run_asl(board, camera, tracker, window, detect):
    state = AslKeyboard(board)
    stamp = -1
    typed_at, pair = perf_counter(), HandPair()
    pair.since = pair.both_at = typed_at      # the two hands that opened this screen do not close it
    pair.fired = True
    state.speller.ignore("ESPACE")
    while True:
        ok, frame = camera.read()
        if not ok or frame is None:
            return "Camera indisponible."
        now = perf_counter()
        frame = cv2.flip(frame, 1)
        stamp = max(stamp + 1, int(now * 1000))
        hands = detect(tracker, frame, stamp)
        aspect = frame.shape[1] / frame.shape[0]
        hand, both, switch = pair.update(hands, aspect, now)
        if switch:
            return "Souris. Deux mains ouvertes : signes."
        if both:
            state.speller.ignore("ESPACE")
        else:
            state.update(hand, aspect, now)
        cv2.imshow(window, draw(state, frame, hand))
        key = cv2.waitKey(1) & 0xff
        if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            return "Retour a la souris. Ouvrez la main."
        if key in (8, 127):
            board.text = board.text[:-1]
        elif key == 32:
            board.text += " "
        elif key in b"123":
            board.accept(key - ord("1"))
        # A key kept down repeats, and the K that opened this window must not teach a K.
        held, typed_at = now - typed_at < 1, now if key != 0xff else typed_at
        if not held and chr(key).upper() in ALPHABET and state.teach(chr(key).upper()):
            try:
                save_personal(state.personal)
            except OSError:
                state.message = "Appris pour cette session seulement (écriture impossible)."
