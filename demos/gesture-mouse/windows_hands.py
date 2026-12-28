"""Mouse, hand signs and AZERTY keyboard for the whole Windows desktop, in one bar.

The bar never takes the focus, so the text goes to the application in use. Signs are only
typed in the sign mode. The mode is chosen with F9 or by clicking the bar.
"""

import ctypes
from ctypes import wintypes
import os
from threading import Event, Thread
from time import perf_counter, sleep

import cv2
import numpy as np

from asl_keyboard import (ACCENT, CELL, CHART, INK, MUTED, NAMES, YELLOW, AslKeyboard, cell, chart, write)
from asl_letters import SIGNS
from fluid_mouse import FluidMouse
from fluid_windows import FluidPointer, WindowsOutput
from group_keyboard import GroupKeyboard
from hand_pair import HandPair
from latest_camera import HandStream
from live_keyboard import Input, InputData, KeyboardInput, WindowsTyping, unicode_events
from mouse_scene import skeleton

TITLE = "GhostDesk Windows"
BACK, ENTER = 0x08, 0x0D
STRIP = 112
MODES = ("souris", "signes", "clavier")
WIDTHS = {"souris": 760, "signes": 760, "clavier": 900}
KEY = 60        # height of a key of the AZERTY keyboard
ROWS = ("1234567890", "azertyuiop", "qsdfghjklm", "wxcvbnéèàç")


def buttons(mode):
    """Everything that can be clicked in the bar: name -> rectangle."""
    w = WIDTHS[mode]
    found = {name: (w - 212, 8 + 33 * i, w - 112, 38 + 33 * i) for i, name in enumerate(MODES)}
    found["entree"], found["pause"] = (w - 106, 8, w - 8, 71), (w - 106, 74, w - 8, 104)
    if mode == "clavier":
        size = w / 10
        for row, letters in enumerate(ROWS):
            for i, letter in enumerate(letters):
                found[letter] = (round(i * size) + 3, STRIP + KEY * row + 3, round((i + 1) * size) - 3, STRIP + KEY * (row + 1) - 3)
        left, top = 0, STRIP + KEY * len(ROWS)
        for name, span in (("'", 1), (",", 1), (".", 1), ("?", 1), ("ESPACE", 3), ("EFFACER", 1.5), ("entree2", 1.5)):
            found[name] = (round(left * size) + 3, top + 3, round((left + span) * size) - 3, top + KEY - 3)
            left += span
        for i in range(3):
            found[f"mot{i}"] = (150 + 176 * i, 44, 320 + 176 * i, 78)
    return found


def key_events(code, count=1):
    return [Input(1, InputData(keyboard=KeyboardInput(code, 0, flag, 0, 0)))
            for _ in range(count) for flag in (0, 2)]


class DesktopTyping(WindowsTyping):
    def __init__(self):
        super().__init__()
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetConsoleWindow.restype = wintypes.HWND
        self.console = kernel.GetConsoleWindow()
        self.bar = None

    def clicked_away(self):
        """The mouse button was used outside the bar since the last call."""
        if not self.api.GetAsyncKeyState(0x01) & 0x8001:
            return False
        point, area = wintypes.POINT(), wintypes.RECT()
        self.api.GetCursorPos(ctypes.byref(point))
        inside = self.bar and self.api.GetWindowRect(wintypes.HWND(self.bar), ctypes.byref(area)) and (
            area.left <= point.x < area.right and area.top <= point.y < area.bottom)
        return not inside

    def target(self):
        """The window that would receive the text, or None if it is GhostDesk itself."""
        handle, title = self.foreground()
        if handle is None or handle[1] == os.getpid() or handle[0] == self.console:
            return None, ""
        return handle, title

    def edit(self, target, erase=0, text="", enter=False):
        """Returns an error message, or None once Windows accepted the keys."""
        events = key_events(BACK, erase) + unicode_events(text) + (key_events(ENTER) if enter else [])
        if any(self.held(key) for key in (0x10, 0x11, 0x12, 0x5B, 0x5C)):
            return "Relâchez Ctrl, Alt, Maj ou Windows."
        if self.foreground()[0] != target:
            return "La fenêtre a changé."
        batch = (Input * len(events))(*events)
        if self.api.SendInput(len(batch), batch, ctypes.sizeof(Input)) != len(batch):
            return "Windows a bloqué la saisie dans cette application."
        return None


class Typer:
    """Copies what the signs or the AZERTY keyboard write into the application in use."""

    def __init__(self, keyboard, output):
        self.keyboard, self.output = keyboard, output
        self.last_target = None
        self.title = ""

    def forget(self):
        """The caret may have moved: suggestions start again from an empty word."""
        self.keyboard.board.text = ""
        self.keyboard.proposed = None

    def follow(self):
        """Look at which window is in use. A new window or a click starts a new word."""
        target, self.title = self.output.target()
        if self.output.clicked_away() or target != self.last_target:
            self.last_target = target
            self.forget()
        return target

    def copy(self, target, before, erase_one=False, enter=False):
        """Bring the application from `before` to the text of the board."""
        board = self.keyboard.board
        same = len(os.path.commonprefix((before, board.text)))
        erase, text = len(before) - same, board.text[same:]
        if erase_one:
            erase, text = 1, ""         # also erases text that was not typed here
        if not erase and not text and not enter:
            return
        error = "Cliquez d'abord dans une application." if target is None else self.output.edit(target, erase, text, enter)
        if error:
            board.text, self.keyboard.proposed = before, None
            self.keyboard.message = error
        elif enter:
            self.forget()

    def sign(self, hand, aspect, now):
        target, before = self.follow(), self.keyboard.board.text
        key = self.keyboard.update(hand, aspect, now)
        if key:
            self.copy(target, before, erase_one=key == "EFFACER")

    def press(self, name):
        """A key of the bar was clicked."""
        target, board = self.follow(), self.keyboard.board
        before = board.text
        self.keyboard.message = ""
        if name.startswith("entree"):
            return self.copy(target, before, enter=True)
        if name == "EFFACER":
            board.text = before[:-1]
        elif name.startswith("mot"):
            board.accept(int(name[3:]))
        else:
            board.text += " " if name == "ESPACE" else name
        self.copy(target, before, erase_one=name == "EFFACER")


class Control:
    """Which of the mouse, the signs and the keyboard is in charge."""

    OPEN = 3.0      # an open hand this long goes from the signs back to the mouse (s)

    def __init__(self, pointer, mouse, typer):
        self.pointer, self.mouse, self.typer = pointer, mouse, typer
        self.mode, self.paused = "souris", False
        self.hover = None
        self.pair = HandPair()
        self.open_since = None

    @property
    def signs(self):
        return self.mode == "signes"

    def switch(self, mode=None):
        """Go to a mode, or to the next one."""
        mode = mode or MODES[(MODES.index(self.mode) + 1) % len(MODES)]
        if mode == self.mode:
            return
        if "signes" in (mode, self.mode):       # the hand stops or starts being a mouse
            self.pointer.pause()
            self.pointer.blocked = False
            self.mouse.cancel()
            self.typer.keyboard.speller.reset()
        self.mode, self.paused, self.open_since, self.hover = mode, False, None, None
        self.typer.forget()
        self.typer.keyboard.message = "Deux mains ouvertes : retour à la souris" if self.signs else ""

    def click(self, name):
        if name in MODES:
            self.switch(name)
        elif name == "pause":
            self.pause()
        else:
            self.typer.press(name)

    def pause(self):
        if self.signs:
            self.paused = not self.paused
            self.typer.keyboard.speller.reset()
        else:
            self.pointer.pause()

    def see(self, hands, aspect, now):
        """One camera image. Two open hands go from the signs to the mouse and back."""
        hand, both, switch = self.pair.update(hands, aspect, now)
        if switch:
            self.switch("souris" if self.signs else "signes")
            if self.mode == "souris":
                self.pointer.start(self.mouse, now)
        if both:
            if self.signs:
                self.typer.keyboard.speller.ignore("ESPACE")    # an open hand would type a space
            elif self.pointer.active:
                point, event = self.mouse.update(None, now, aspect)     # still, and ends a drag
                self.pointer.update(self.mouse, True, point, event, now)
            return hand
        self.update(hand, aspect, now)
        return hand

    def update(self, hand, aspect, now):
        if not self.signs:
            point, event = self.mouse.update(hand, now, aspect)
            self.pointer.update(self.mouse, hand is not None, point, event, now)
            if self.mode == "clavier":
                self.typer.follow()
            return
        if self.paused:
            return
        self.typer.sign(hand, aspect, now)
        if self.typer.keyboard.speller.sign != "ESPACE":
            self.open_since = None
        elif self.open_since is None:
            self.open_since = now
        elif now - self.open_since > self.OPEN:
            self.switch("souris")


def draw_bar(control, frame, hand):
    """The strip, with the chart of signs or the AZERTY keyboard below it."""
    width, places = WIDTHS[control.mode], buttons(control.mode)
    canvas = np.full((STRIP + (KEY * 5 if control.mode == "clavier" else 0), width, 3), (34, 27, 22), np.uint8)
    keyboard, pointer = control.typer.keyboard, control.pointer
    speller = keyboard.speller
    h, w = frame.shape[:2]
    view = cv2.resize(frame, (128, 96))
    skeleton(view, hand)
    canvas[8:104, 8:136] = view
    if control.signs:
        ring = (190, 56)
        cv2.circle(canvas, ring, 40, (62, 51, 42), 6, cv2.LINE_AA)
        if speller.progress:
            cv2.ellipse(canvas, ring, (40, 40), -90, 0, 360 * speller.progress, ACCENT, 6, cv2.LINE_AA)
        sign = "..." if keyboard.model is None else speller.sign or "?"
        write(canvas, NAMES.get(sign, sign), *ring, 38 if len(sign) == 1 else 14,
              ACCENT if speller.sign and speller.sign == speller.used else INK, True)
        write(canvas, (keyboard.board.text[-24:] + "|"), 246, 6, 21)
        for i, word in enumerate(keyboard.board.suggestions):
            write(canvas, word, 246 + 100 * i, 36, 15, YELLOW)
        write(canvas, "PAUSE" if control.paused else keyboard.message[:44], 246, 60, 13, ACCENT)
        write(canvas, ("Écrit dans : " + control.typer.title[:32]) if control.typer.title else "Cliquez dans une application", 246, 82, 13, MUTED)
        full = chart(keyboard.left)
        signs = full[CHART[1]:CHART[1] + 2 * CELL[1], CHART[0]:CHART[0] + 14 * CELL[0]]
        if hand is not None and speller.sign:
            signs = signs.copy()
            x, y = np.array(cell(SIGNS.index(speller.sign))) - CHART
            cv2.rectangle(signs, (x + 2, y + 2), (x + CELL[0] - 2, y + CELL[1] - 2), ACCENT, 3)
        canvas = np.vstack((canvas, cv2.resize(signs, (width, 160), interpolation=cv2.INTER_AREA)))
    else:
        state = ("Curseur levé" if control.mouse.fist else "Souris active") if pointer.active else "Montrez la paume ouverte 1 s"
        color = ACCENT if pointer.active else INK
        if control.mode == "clavier":
            write(canvas, keyboard.board.text[-34:] + "|", 150, 8, 22)
            write(canvas, keyboard.message or state + ("  ·  écrit dans : " + control.typer.title[:36] if control.typer.title
                                                       else "  ·  cliquez dans une application"), 150, 84, 13, color)
        else:
            write(canvas, state, 150, 6, 22, color)
            write(canvas, "Pince : clic ou glisser     V : défiler     Poing : replacer la main", 150, 42, 13, MUTED)
            write(canvas, "Deux mains ouvertes : signes     F9 : mode suivant     Échap : quitter", 150, 62, 13, MUTED)
            cv2.rectangle(canvas, (150, 92), (width - 224, 98), (62, 51, 42), -1)
            done = 1 if pointer.active else pointer.progress
            cv2.rectangle(canvas, (150, 92), (150 + int((width - 374) * done), 98), ACCENT, -1)
    labels = {"souris": "Souris", "signes": "Signes", "clavier": "Clavier", "entree": "Entrée", "entree2": "Entrée",
              "ESPACE": "espace", "EFFACER": "effacer", "pause": "Reprendre" if control.paused else "Pause F8"}
    words = keyboard.board.suggestions
    for name, (left, top, right, bottom) in places.items():
        text = labels.get(name, name)
        if name.startswith("mot"):
            if int(name[3:]) >= len(words):
                continue
            text = words[int(name[3:])]
        letter = len(name) == 1
        color = (122, 84, 38) if name == control.mode else (110, 88, 70) if name == control.hover else (62, 51, 42)
        cv2.rectangle(canvas, (left, top), (right, bottom), color, -1)
        write(canvas, text, (left + right) // 2, (top + bottom) // 2, 26 if letter else 16,
              YELLOW if name.startswith("mot") else INK, True)
    return canvas


class Bar:
    """An always visible window that never becomes the active one."""

    def __init__(self):
        api = ctypes.WinDLL("user32", use_last_error=True)
        api.FindWindowW.argtypes, api.FindWindowW.restype = (wintypes.LPCWSTR, wintypes.LPCWSTR), wintypes.HWND
        api.GetWindowLongPtrW.argtypes, api.GetWindowLongPtrW.restype = (wintypes.HWND, ctypes.c_int), ctypes.c_ssize_t
        api.SetWindowLongPtrW.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t)
        api.SetWindowLongPtrW.restype = ctypes.c_ssize_t
        api.SetWindowPos.argtypes = (wintypes.HWND, wintypes.HWND, *[ctypes.c_int] * 4, wintypes.UINT)
        api.GetForegroundWindow.restype = wintypes.HWND
        api.SetForegroundWindow.argtypes = (wintypes.HWND,)
        self.api, self.shape = api, None
        previous = api.GetForegroundWindow()
        cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
        self.handle = api.FindWindowW(None, TITLE)
        # no activation, always on top, not in the task switcher
        api.SetWindowLongPtrW(self.handle, -20, api.GetWindowLongPtrW(self.handle, -20) | 0x08000000 | 0x8 | 0x80)
        if previous:
            api.SetForegroundWindow(previous)

    def show(self, canvas):
        cv2.imshow(TITLE, canvas)
        if canvas.shape != self.shape:
            self.shape = canvas.shape
            area = wintypes.RECT()
            self.api.SystemParametersInfoW(0x30, 0, ctypes.byref(area), 0)      # screen without the taskbar
            x, y = area.right - canvas.shape[1] - 24, area.bottom - canvas.shape[0] - 48
            self.api.SetWindowPos(self.handle, -1, x, y, 0, 0, 0x0001 | 0x0010)     # keep size, no activation

    @property
    def closed(self):
        return cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1


def run_windows_hands(camera, tracker, detect, signs=False):
    output, typing = WindowsOutput(), DesktopTyping()
    control = Control(FluidPointer(output), FluidMouse(), Typer(AslKeyboard(GroupKeyboard()), typing))
    if signs:
        control.switch("signes")
    stop, pressed = Event(), {0x77: Event(), 0x78: Event()}
    wanted = []

    # Watched apart, so that the keys work even while an image is being processed.
    def monitor():
        old = {code: output.held(code) for code in pressed}
        while not stop.wait(0.02):
            if output.held(0x1B):
                stop.set()
            for code, event in pressed.items():
                held = output.held(code)
                if held and not old[code]:
                    event.set()
                old[code] = held

    down = [None]

    def click(event, x, y, flags, data):
        name = next((name for name, (a, b, c, d) in buttons(control.mode).items() if a <= x <= c and b <= y <= d), None)
        control.hover = name
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONDBLCLK):
            down[0] = name
        elif event == cv2.EVENT_LBUTTONUP:
            if name is not None and name == down[0]:
                wanted.append(name)
            down[0] = None

    bar = Bar()
    typing.bar = bar.handle
    cv2.setMouseCallback(TITLE, click)
    watcher = Thread(target=monitor, daemon=True)
    watcher.start()
    hands = HandStream(camera, tracker, detect)
    try:
        while not stop.is_set():
            for code, action in ((0x77, control.pause), (0x78, control.switch)):
                if pressed[code].is_set():
                    pressed[code].clear()
                    action()
            while wanted:
                control.click(wanted.pop(0))
            result = hands.poll()
            if result is None:
                if not hands.running:
                    if hands.error:
                        raise hands.error
                    return
                now = perf_counter()
                if control.mouse.last is not None and now - control.mouse.last > 1:
                    control.pointer.pause()     # the camera is stuck: never keep a button down
                control.pointer.glide(control.mouse, now)
                sleep(0.005)
                continue
            now, aspect, seen, frame = result
            hand = control.see(seen, aspect, now)
            bar.show(draw_bar(control, frame, hand))
            cv2.waitKey(1)
            if bar.closed:
                return
    finally:
        stop.set()
        control.pointer.pause()
        hands.stop()
        watcher.join(timeout=0.2)
