from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from asl_keyboard import AslKeyboard, draw, examples
from asl_letters import SIGNS, LetterModel, load_personal, save_personal
from group_keyboard import GroupKeyboard


class P:
    def __init__(self, xyz):
        self.x, self.y, self.z = xyz


def shape(letter):
    return examples()[SIGNS.index(letter)].copy()


def turned(xyz, degrees):
    a = np.radians(degrees)
    out = xyz.copy()
    out[:, :2] = (xyz[:, :2] - xyz[0, :2]) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + xyz[0, :2]
    return out


class AslTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = LetterModel(count=400)

    def setUp(self):
        self.keyboard = AslKeyboard(GroupKeyboard(), self.model)
        self.now = 0.0
        self.at = np.array([0.6, 0.5, 0.0])

    def show(self, xyz, seconds=0.9, move=(0, 0)):
        frames = round(seconds * 30)
        for _ in range(frames):
            self.now += 1 / 30
            self.at = self.at + np.array([*move, 0]) / frames
            self.keyboard.update(None if xyz is None else [P(v) for v in (xyz * 0.15 + self.at) * [0.75, 1, 1]], 4 / 3, self.now)

    @property
    def text(self):
        return self.keyboard.board.text

    def test_every_sign_of_the_chart_types_its_key(self):
        for letter in "abcdefghijklmnopqrstuvwxyz":
            self.show(shape(letter.upper()))
        self.assertEqual(self.text, "abcdefghijklmnopqrstuvwxyz")
        self.show(shape("EFFACER"))
        self.assertEqual(self.text, "abcdefghijklmnopqrstuvwxy")

    def test_open_hand_is_a_space_then_the_proposed_word(self):
        for letter in "je":
            self.show(shape(letter.upper()))
        self.show(shape("ESPACE"))
        self.assertEqual(self.text, "je ")
        for letter in "su":
            self.show(shape(letter.upper()))
        word = self.keyboard.board.suggestions[0]
        self.show(shape("ESPACE"), 2.2)
        self.assertEqual(self.text, f"je {word} ")
        self.show(shape("ESPACE"), 3)
        self.assertEqual(self.text, f"je {word} ")

    def test_held_sign_types_once_and_sliding_doubles_it(self):
        self.show(shape("L"), 3)
        self.assertEqual(self.text, "l")
        self.show(shape("L"), 0.3, move=(0.2, 0))
        self.show(shape("L"), 0.9)
        self.assertEqual(self.text, "ll")

    def test_quick_or_moving_signs_are_ignored(self):
        self.show(shape("B"), 0.4)
        self.show(None, 0.5)
        self.show(shape("B"), 1.0, move=(0.4, 0))
        self.assertEqual(self.text, "")

    def test_correction_changes_the_answer_and_is_saved(self):
        # an unusual A, which the model takes for something else
        odd = 0.5 * shape("S") + 0.5 * shape("O")
        before = SIGNS[self.model(odd).argmax()]
        wanted = next(letter for letter in "AET" if letter != before)
        self.show(odd, 0.5)
        self.assertTrue(self.keyboard.teach(wanted))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "asl.npz"
            save_personal(self.keyboard.personal, path)
            model = LetterModel(load_personal(path), count=400)
        self.assertEqual(SIGNS[model(turned(odd, 6)).argmax()], wanted)
        kept = np.mean([SIGNS[model(shape(letter)).argmax()] == letter for letter in SIGNS])
        self.assertGreater(kept, 0.9)

    def test_every_state_can_be_drawn(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        self.assertEqual(draw(self.keyboard, frame, None).shape, (620, 960, 3))
        self.show(shape("Y"), 0.5)
        hand = [P(v) for v in (shape("Y") * 0.15 + self.at) * [0.75, 1, 1]]
        self.keyboard.left = True
        self.assertEqual(draw(self.keyboard, frame, hand).shape, (620, 960, 3))


if __name__ == "__main__":
    unittest.main()
