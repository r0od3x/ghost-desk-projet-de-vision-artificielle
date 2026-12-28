import unittest

import numpy as np

from asl_keyboard import AslKeyboard
from asl_letters import LetterModel, SIGNS, latest
from fluid_mouse import FluidMouse
from fluid_windows import FluidPointer
from group_keyboard import GroupKeyboard
from hand_pair import HandPair
from test_asl import P, shape
from test_fluid_mouse import FakeOutput
from windows_hands import MODES, Control, Typer, buttons, draw_bar, key_events


class FakeApp:
    """A text field in another application."""

    def __init__(self):
        self.text, self.handle, self.error, self.click = "", (5, 99), None, False

    def target(self):
        return self.handle, "Bloc-notes"

    def clicked_away(self):
        return self.click

    def edit(self, target, erase=0, text="", enter=False):
        if self.error:
            return self.error
        self.text = self.text[:len(self.text) - erase] + text + ("\n" if enter else "")


class WindowsHandsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = LetterModel(count=400)

    def setUp(self):
        self.app, self.out, self.now = FakeApp(), FakeOutput(), 0.0
        self.control = Control(FluidPointer(self.out), FluidMouse(),
                               Typer(AslKeyboard(GroupKeyboard(), self.model), self.app))

    def show(self, sign, seconds=0.9):
        hand = None if sign is None else [P(v) for v in (shape(sign) * 0.15 + [0.6, 0.5, 0]) * [0.75, 1, 1]]
        for _ in range(round(seconds * 30)):
            self.now += 1 / 30
            self.control.update(hand, 4 / 3, self.now)

    def spell(self, word):
        for letter in word:
            self.show(letter.upper())

    def test_nothing_is_typed_in_the_mouse_mode(self):
        self.spell("ab")
        self.assertEqual(self.app.text, "")

    def test_signs_words_and_deletion_reach_the_application(self):
        self.control.switch("signes")
        self.spell("je")
        self.show("ESPACE")
        self.spell("su")
        word = self.control.typer.keyboard.board.suggestions[0]
        self.show("ESPACE", 2.0)
        self.assertEqual(self.app.text, f"je {word} ")
        self.show("EFFACER")
        self.assertEqual(self.app.text, f"je {word}")
        self.show("EFFACER", 2)
        self.assertLess(len(self.app.text), len(word) + 1)

    def test_existing_text_can_be_deleted_and_enter_sent(self):
        self.app.text = "abc"
        self.control.switch("signes")
        self.show("EFFACER")
        self.assertEqual(self.app.text, "ab")
        self.control.click("entree")
        self.assertEqual(self.app.text, "ab\n")

    def test_another_window_or_a_click_starts_a_new_word(self):
        for change in ("window", "click"):
            with self.subTest(change):
                self.setUp()
                self.control.switch("signes")
                self.spell("su")
                if change == "window":
                    self.app.handle = (6, 99)
                else:
                    self.app.click = True
                self.show(None, 0.1)
                self.app.click = False
                self.assertEqual(self.control.typer.keyboard.board.text, "")
                self.assertEqual(self.app.text, "su")

    def test_blocked_typing_does_not_change_the_draft(self):
        self.control.switch("signes")
        self.app.error = "bloque"
        self.spell("a")
        self.assertEqual(self.control.typer.keyboard.board.text, "")
        self.assertEqual(self.control.typer.keyboard.message, "bloque")

    def test_open_hand_goes_back_to_the_mouse(self):
        self.control.switch("signes")
        self.show("ESPACE", 4)
        self.assertFalse(self.control.signs)
        self.show("ESPACE", 1.3)
        self.assertTrue(self.control.pointer.active)
        self.control.switch("clavier")      # the hand is still the mouse
        self.assertTrue(self.control.pointer.active)
        self.control.switch("signes")
        self.assertFalse(self.control.pointer.active)

    def test_pause_stops_the_signs(self):
        self.control.switch("signes")
        self.control.pause()
        self.spell("ab")
        self.assertEqual(self.app.text, "")
        self.control.pause()
        self.spell("a")
        self.assertEqual(self.app.text, "a")

    def test_azerty_types_words_and_edits(self):
        self.control.click("clavier")
        for name in ("j", "e", "ESPACE", "s", "u"):
            self.control.click(name)
        word = self.control.typer.keyboard.board.suggestions[0]
        self.control.click("mot0")
        self.assertEqual(self.app.text, f"je {word} ")
        self.control.click("EFFACER")
        self.control.click("é")
        self.control.click("entree2")
        self.assertEqual(self.app.text, f"je {word}é\n")
        self.control.click("mot2")      # nothing proposed: nothing happens
        self.assertEqual(self.app.text, f"je {word}é\n")

    def two(self, seconds, left="ESPACE", right="ESPACE", swap=False):
        for i in range(round(seconds * 30)):
            self.now += 1 / 30
            hands = [[P(v) for v in (shape(sign) * 0.12 + [x, 0.5, 0]) * [0.75, 1, 1]] for sign, x in ((left, 0.35), (right, 1.0))]
            self.control.see(hands[::-1] if swap and i % 2 else hands, 4 / 3, self.now)

    def one(self, sign, seconds=0.9, x=1.0):
        for _ in range(round(seconds * 30)):
            self.now += 1 / 30
            self.control.see([[P(v) for v in (shape(sign) * 0.12 + [x, 0.5, 0]) * [0.75, 1, 1]]], 4 / 3, self.now)

    def test_two_open_hands_switch_to_the_signs_and_back(self):
        self.two(2)
        self.assertEqual(self.control.mode, "signes")       # once, however long they are held
        self.one("ESPACE", 1.5)                             # the hand that is lowered last
        self.assertEqual(self.app.text, "")
        self.one("A")
        self.one("ESPACE")
        self.assertEqual(self.app.text, "a ")
        self.two(1)
        self.assertEqual(self.control.mode, "souris")
        self.assertTrue(self.control.pointer.active)        # no need to show the palm again
        self.assertEqual(self.app.text, "a ")

    def test_other_pairs_of_hands_do_not_switch(self):
        for left, right in (("ESPACE", "A"), ("S", "S"), ("V", "ESPACE")):
            self.two(1, left, right)
        self.assertEqual(self.control.mode, "souris")

    def test_two_open_hands_release_a_drag(self):
        self.control.switch("clavier")
        self.control.pointer.start(self.control.mouse, self.now)
        self.control.pointer.button = "up"
        self.control.mouse.pressed, self.control.mouse.last = True, self.now
        self.two(0.4)
        self.assertEqual(self.out.sent, ["up"])

    def test_the_same_hand_is_followed_when_the_order_changes(self):
        pair, places = HandPair(), []
        a, b = ([P(v) for v in (shape("A") * 0.12 + [x, 0.5, 0]) * [0.75, 1, 1]] for x in (0.35, 1.0))
        pair.update([b], 4 / 3, 0)
        for i in range(1, 9):
            hand, both, _ = pair.update([a, b] if i % 2 else [b, a], 4 / 3, i / 30)
            places.append(hand is b)
            self.assertFalse(both)
        self.assertTrue(all(places))
        self.assertIsNotNone(pair.update([a], 4 / 3, 2)[0])

    def test_f9_goes_round_the_modes(self):
        seen = []
        for _ in MODES:
            seen.append(self.control.mode)
            self.control.switch()
        self.assertEqual((*seen, self.control.mode), (*MODES, "souris"))

    def test_buttons_do_not_overlap_and_every_mode_is_drawn(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        for mode in MODES:
            self.control.switch(mode)
            canvas = draw_bar(self.control, frame, None)
            used = np.zeros(canvas.shape[:2], int)
            for left, top, right, bottom in buttons(mode).values():
                self.assertTrue(0 <= left < right <= canvas.shape[1] and 0 <= top < bottom <= canvas.shape[0])
                used[top:bottom, left:right] += 1
            self.assertEqual(used.max(), 1)

    def test_keys_are_pressed_then_released(self):
        self.assertEqual([(e.data.keyboard.vk, e.data.keyboard.flags) for e in key_events(8, 2)], [(8, 0), (8, 2)] * 2)

    def test_one_letter_cannot_crowd_out_the_corrections(self):
        self.assertEqual(latest([("A", 0)] + [("K", i) for i in range(60)]), [("A", 0), ("K", 57), ("K", 58), ("K", 59)])


if __name__ == "__main__":
    unittest.main()
