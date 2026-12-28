"""The same targets with the original and the fluid cursor: time and missed clicks."""

import csv
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import cv2
import numpy as np

from fluid_mouse import FluidMouse, Glide
from mouse_gestures import HEIGHT, WIDTH, HandMouse
from mouse_scene import skeleton, write_label

CURSORS = {"original": HandMouse, "fluide": FluidMouse}
RESULTS = Path(__file__).parent / "results" / "cibles.csv"
# x, y, radius. Fixed, so that every cursor and every person gets the same series.
TARGETS = ((760, 200, 45), (220, 470, 45), (700, 480, 30), (260, 190, 30), (480, 330, 22),
           (820, 330, 30), (150, 330, 22), (600, 160, 22), (560, 510, 45), (340, 300, 30))


class Series:
    """One cursor on all targets. Feed it the cursor output."""

    LIMIT = 20.0    # a target is abandoned after this time (s)

    def __init__(self, targets=TARGETS):
        self.targets = targets
        self.rows = []
        self.started = self.pressed = None
        self.misses = 0

    @property
    def target(self):
        return self.targets[len(self.rows)] if len(self.rows) < len(self.targets) else None

    def update(self, point, event, now):
        if self.target is None:
            return
        if self.started is None:
            self.started = now
        x, y, radius = self.target
        if event == "down":
            self.pressed = np.hypot(point[0] - x, point[1] - y) <= radius
        elif event == "cancel" and self.pressed is not None:
            self.misses, self.pressed = self.misses + 1, None
        elif event == "up" and self.pressed is not None:
            hit, self.pressed = self.pressed, None
            if hit:
                return self.close(True, now)
            self.misses += 1
        if now - self.started > self.LIMIT:
            self.close(False, now)

    def close(self, hit, now):
        self.rows.append((hit, now - self.started, self.misses))
        self.started, self.pressed, self.misses = now, None, 0

    def summary(self):
        times = [seconds for hit, seconds, _ in self.rows if hit]
        return {"reussies": len(times), "cibles": len(self.rows),
                "temps_median": median(times) if times else float("nan"),
                "clics_rates": sum(misses for *_, misses in self.rows)}


def save(name, order, series, path=RESULTS):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    stamp = datetime.now().isoformat(timespec="seconds")
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if new:
            writer.writerow(("date", "curseur", "ordre", "cible", "rayon_px", "reussie", "secondes", "clics_rates"))
        for i, (hit, seconds, misses) in enumerate(series.rows):
            writer.writerow((stamp, name, order, i + 1, series.targets[i][2], int(hit), f"{seconds:.3f}", misses))


def run_targets(camera, tracker, detect, title="GhostDesk - comparaison des curseurs"):
    names, results = ["original", "fluide"], {}
    order, series, mouse, glide, stamp = 0, None, None, None, -1
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    while True:
        ok, frame = camera.read()
        if not ok or frame is None:
            raise RuntimeError("La camera a cesse de fournir des images.")
        now = perf_counter()
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        stamp = max(stamp + 1, int(now * 1000))
        hands = detect(tracker, frame, stamp)
        hand = hands[0] if hands else None
        canvas = np.full((HEIGHT, WIDTH, 3), (34, 27, 23), np.uint8)
        done = order >= len(names)
        if series is not None:
            point, event = mouse.update(hand, now, w / h)
            series.update(point, event, now)
            if series.target is None:
                save(names[order], order + 1, series)
                results[names[order]] = series.summary()
                print(names[order], results[names[order]], flush=True)
                order, series = order + 1, None
            else:
                x, y, radius = series.target
                cv2.circle(canvas, (x, y), radius, (95, 228, 177), -1, cv2.LINE_AA)
                color = (100, 255, 150) if mouse.pressed else (255, 235, 140)
                write_label(canvas, f"{names[order]}   {len(series.rows) + 1}/{len(series.targets)}", (20, 35), 0.7)
                # Only the fluid cursor has positions between two camera images.
                while glide is not None and not camera.waiting:
                    view = canvas.copy()
                    cv2.circle(view, tuple(glide.update(mouse, perf_counter()).astype(int)), 9, color, 2, cv2.LINE_AA)
                    cv2.imshow(title, view)
                    if cv2.pollKey() & 0xff == 27:
                        return
                    sleep(0.004)
                shown = point if glide is None else glide.update(mouse, perf_counter())
                cv2.circle(canvas, tuple(shown.astype(int)), 9, color, 2, cv2.LINE_AA)
        else:
            thumb = cv2.resize(frame, (320, 240))
            skeleton(thumb, hand)
            canvas[60:300, 320:640] = thumb
            lines = [f"{name} : {r['temps_median']:.2f} s par cible, {r['clics_rates']} clics rates, "
                     f"{r['reussies']}/{r['cibles']} cibles" for name, r in results.items()]
            lines += (["Resultats ajoutes a results/cibles.csv.   Echap : quitter"] if done else
                      [f"Curseur {names[order]} : cliquez les cibles vertes en pincant pouce + index.",
                       "L'index dirige le curseur." if names[order] == "original" else
                       "La paume dirige. Poing ferme : replacer la main.",
                       "Espace : commencer" + ("   O : commencer par l'autre curseur" if not order else "")])
            for i, text in enumerate(lines):
                write_label(canvas, text, (90, 370 + 38 * i), 0.62)
        cv2.imshow(title, canvas)
        key = cv2.waitKey(1) & 0xff
        if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            return
        if series is None and not done:
            if key in (ord("o"), ord("O")) and order == 0:
                names.reverse()
            elif key == 32:
                series, mouse = Series(), CURSORS[names[order]]()
                glide = Glide(mouse.point) if isinstance(mouse, FluidMouse) else None
