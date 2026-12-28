"""Standalone gesture exercises with a camera-controlled cursor."""

import argparse
import sys
from importlib import import_module
from pathlib import Path
from threading import Thread
from time import monotonic, perf_counter, sleep
from zipfile import BadZipFile

import cv2
import numpy as np

from fluid_mouse import FluidMouse, Glide
from hand_pair import HandPair
from gesture_learning import GestureModel, GuidedCapture, PROFILE, features
from latest_camera import LatestCamera
from mouse_gestures import HandMouse
from mouse_scene import Practice, draw, draw_capture, contains, TABS, TARGET, DROP, PC_BUTTON, WIDTH, HEIGHT
from pointer_forecast import PointerForecast


def make_tracker(model, *, num_hands=1):
    import mediapipe as mp
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=num_hands,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def landmarks(tracker, frame, timestamp):
    import mediapipe as mp
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    # The mouse and keyboard screens share one tracker but count time apart. MediaPipe
    # stops with an error unless each timestamp is greater than the previous one.
    timestamp = max(timestamp, getattr(tracker, "last_timestamp", -1) + 1)
    tracker.last_timestamp = timestamp
    hands = tracker.detect_for_video(image, timestamp).hand_landmarks
    return hands[:1] if getattr(tracker, "one_hand", False) else hands


def run_replay(title):
    from demo_replay import replay_frames

    frame = np.full((480, 640, 3), (61, 49, 37), np.uint8)
    forecast = PointerForecast()
    paused = False
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    while True:
        practice, mouse = Practice(), HandMouse()
        for i, (mode, hand, caption) in enumerate(replay_frames()):
            now = i / 30
            if mode != practice.mode:
                practice.set_mode(mode)
                mouse = HandMouse()
                if forecast:
                    forecast.update(None, now)
            point, event = mouse.update(hand, now, 4/3)
            practice.update(point, event, now)
            future = forecast.update(point, now) if forecast else None
            while True:
                canvas = draw(practice, point, mouse, frame, True, paused, hand=hand,
                              vector=features(hand, 4/3), replay=caption, forecast=forecast, future=future)
                cv2.imshow(title, canvas)
                key = cv2.waitKey(30) & 0xff
                if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    return
                if key == 32:
                    paused = not paused
                if key in (ord("p"), ord("P")):
                    forecast = None if forecast else PointerForecast()
                    future = None
                if not paused:
                    break
        if forecast:
            forecast = PointerForecast()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--replay", action="store_true", help="Simulation sans camera")
    modes.add_argument("--desk-test", action="store_true", help="Clavier de bureau sans camera")
    modes.add_argument("--desk", action="store_true", help="Clavier de bureau direct")
    modes.add_argument("--desk-two", action="store_true", help="Deux index, chacun dans sa moitie")
    modes.add_argument("--windows-mouse", action="store_true", help="Souris systeme Windows, maintenir F8")
    modes.add_argument("--windows-fluid", action="store_true", help="Souris, signes et clavier AZERTY pour tout Windows")
    modes.add_argument("--compare", action="store_true", help="Memes cibles avec les deux curseurs, temps et clics rates")
    modes.add_argument("--asl", action="store_true", help="Clavier par signes de la main, inspire de l ASL")
    modes.add_argument("--windows-keyboard", action="store_true", help="Envoyer le brouillon au bureau Windows")
    args = parser.parse_args()
    title = "GhostDesk - souris gestuelle"
    if args.desk_test:
        from group_keyboard import GroupKeyboard
        from desk_keyboard import run_desk
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        try:
            run_desk(GroupKeyboard(), None, None, title)
        finally:
            cv2.destroyAllWindows()
        return
    if args.replay:
        try:
            run_replay(title + " (simulation)")
        finally:
            cv2.destroyAllWindows()
        return
    model = Path(__file__).with_name("hand_landmarker.task")
    if not model.is_file():
        parser.exit(1, "Modele manquant. Telechargez hand_landmarker.task comme indique dans le README.\n")
    if (args.windows_mouse or args.windows_fluid or args.windows_keyboard) and sys.platform != "win32":
        parser.error("Ce mode nécessite Windows.")
    if args.desk or args.desk_two or args.windows_mouse or args.windows_fluid or args.compare or args.asl or args.windows_keyboard:
        camera = (LatestCamera if args.windows_fluid or args.compare or args.asl else cv2.VideoCapture)(args.camera)
        try:
            if not camera.isOpened():
                parser.error("Camera indisponible. Fermez les autres apercus.")
            with make_tracker(model, num_hands=2 if args.desk_two or args.windows_fluid or args.asl else 1) as tracker:
                if args.windows_fluid:
                    from windows_hands import run_windows_hands
                    run_windows_hands(camera, tracker, landmarks)
                elif args.asl:
                    from asl_keyboard import run_asl
                    from group_keyboard import GroupKeyboard
                    title = "GhostDesk - Clavier par signes"
                    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
                    run_asl(GroupKeyboard(), camera, tracker, title, landmarks)
                elif args.compare:
                    from target_test import run_targets
                    run_targets(camera, tracker, landmarks)
                elif args.windows_mouse:
                    from live_mouse import run_windows
                    run_windows(camera, tracker, landmarks)
                else:
                    from group_keyboard import GroupKeyboard
                    from desk_keyboard import run_desk
                    title = "GhostDesk - Clavier bureau"
                    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
                    desktop = None
                    if args.windows_keyboard:
                        from live_keyboard import DesktopDraft, WindowsTyping
                        desktop = DesktopDraft(WindowsTyping())
                    run_desk(GroupKeyboard(), camera, tracker, title, dual=args.desk_two, desktop=desktop)
        finally:
            camera.release()
            cv2.destroyAllWindows()
        return
    # Importing SciPy/sklearn on a cold Windows machine can take several seconds.
    # Do it while the camera starts, so the last capture doesn't freeze the UI.
    warmup = Thread(target=import_module, args=("sklearn.svm",), daemon=True)
    warmup.start()
    camera = LatestCamera(args.camera)
    try:
        if not camera.isOpened():
            raise RuntimeError("Camera indisponible. Fermez les autres apercus.")
        with make_tracker(model, num_hands=2) as tracker:
            pair, desktop = HandPair(), False
            cursor = FluidMouse     # F switches back to HandMouse
            mouse, practice = cursor(), Practice()
            glide = glided = None
            practice.message = "La paume dirige, pouce + index clique, le poing leve le curseur. Deux mains ouvertes : signes."
            timestamp = -1
            paused = False
            pending_mode = None
            keyboard = None
            capture = classifier = forecast = None
            learned = False
            if PROFILE.exists():
                try:
                    classifier = GestureModel.load()
                except (OSError, ValueError, KeyError, BadZipFile) as error:
                    print(f"Profil ignore : {error}", flush=True)

            def click_tab(event, x, y, flags, userdata):
                nonlocal pending_mode
                if capture is None and event == cv2.EVENT_LBUTTONDOWN and contains(PC_BUTTON, (x, y)):
                    practice.desktop = True
                elif capture is None and event == cv2.EVENT_LBUTTONDOWN:
                    pending_mode = next((i for i, rect in enumerate(TABS) if contains(rect, (x, y))), None)

            cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(title, click_tab)
            print("Demo ouverte: 1 clics, 2 glisser, 3 defiler, 4 selection. Espace pause.", flush=True)
            while True:
                ok, frame = camera.read()
                if not ok or frame is None or not frame.size:
                    raise RuntimeError("La camera a cesse de fournir des images.")
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                now = perf_counter()    # monotonic() has 15 ms steps on Windows
                timestamp = max(timestamp + 1, int(monotonic() * 1000))
                hands = landmarks(tracker, frame, timestamp) if not paused else []
                hand, both, switch = pair.update(hands, w / h, now)
                if both and capture is None:
                    hand = None         # not a cursor movement
                vector = features(hand, w/h)
                if vector is None:
                    hand = None
                if capture is not None:
                    trained = capture.update(vector, now)
                    if trained is not None:
                        classifier, capture = trained, None
                        print("Matrice (lignes attendues, colonnes predites : ouverte, index, majeur, V)")
                        print(trained.confusion, flush=True)
                        practice.message = "SVM pret. M : activer le SVM. S : sauvegarder les mesures."
                        learned = False
                        continue
                    cv2.imshow(title, draw_capture(capture, frame, hand, warmup.is_alive()))
                    key = cv2.waitKey(1) & 0xff
                    if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    if key == 32 and hand is not None and not warmup.is_alive():
                        capture.start()
                    elif key in (ord("a"), ord("A")):
                        capture = None
                        practice.message = "Apprentissage annule."
                    continue
                pose = classifier.predict(vector) if classifier else None
                old_mode = practice.mode
                if pending_mode is not None:
                    practice.set_mode(pending_mode)
                    pending_mode = None
                    mouse = cursor()
                point, event = mouse.update(hand, now, w / h, pose=pose if learned else None)
                if not paused:
                    practice.update(point, event, now)
                    practice.scroll(getattr(mouse, "scroll_delta", 0.0))
                if practice.mode != old_mode:
                    mouse = cursor()
                    if forecast:
                        forecast.update(None, now)
                future = forecast.update(point if mouse.last is not None else None, now) if forecast else None
                if glided is not mouse:
                    glide, glided = Glide(mouse.point) if isinstance(mouse, FluidMouse) else None, mouse
                while True:     # the screen is faster than the camera: redraw the cursor meanwhile
                    shown = point
                    if glide is not None:
                        shown = glide.update(mouse, perf_counter())
                        if mouse.dragging and not paused:
                            practice.update(shown, None, now)
                    cv2.imshow(title, draw(practice, shown, mouse, frame, hand is not None, paused,
                                           hand=hand, vector=vector, model=classifier, pose=pose,
                                           learned=learned, forecast=forecast, future=future))
                    key = cv2.pollKey() & 0xff
                    if glide is None or key != 0xff or camera.waiting:
                        break
                    sleep(0.004)
                if key in b"+=-" and cursor is FluidMouse:
                    FluidMouse.speed = min(3.0, max(0.4, FluidMouse.speed * (1 / 1.15 if key == ord("-") else 1.15)))
                    practice.message = f"Vitesse du curseur : {FluidMouse.speed:.2f}"
                if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if switch and capture is None:
                    key = ord("l")
                if practice.desktop or key in b"wW":
                    if sys.platform == "win32":
                        desktop = True
                        break
                    practice.desktop = False
                    practice.message = "Ce mode demande Windows."
                if key in (ord("f"), ord("F")):
                    practice.cancel()
                    cursor = HandMouse if cursor is FluidMouse else FluidMouse
                    mouse = cursor()
                    if forecast:
                        forecast.update(None, now)
                    practice.message = "Curseur " + ("fluide : la paume dirige, le poing leve" if cursor is FluidMouse else "original : l'index dirige")
                if key in b"kKlLgGdD":
                    from group_keyboard import GroupKeyboard, run_keyboard
                    keyboard = keyboard or GroupKeyboard()
                    practice.cancel()
                    mouse = cursor()
                    if forecast:
                        forecast.update(None, now)
                    cv2.setMouseCallback(title, lambda *args: None)
                    tracker.one_hand = key not in b"lL"      # these keyboards expect a single hand
                    if key in b"dD":
                        from desk_keyboard import run_desk
                        practice.message = run_desk(keyboard, camera, tracker, title)
                    elif key in b"lL":
                        from asl_keyboard import run_asl
                        practice.message = run_asl(keyboard, camera, tracker, title, landmarks)
                    else:
                        practice.message = run_keyboard(keyboard, camera, tracker, title, key in b"gG")
                    if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    cv2.setMouseCallback(title, click_tab)
                    tracker.one_hand = False
                    pair = HandPair()
                    pair.since = pair.both_at = perf_counter()
                    pair.fired = True
                    pending_mode = None
                    timestamp = int(monotonic()*1000)
                elif key in (ord("r"), ord("R")):
                    mode = practice.mode
                    mouse, practice = cursor(), Practice()
                    practice.set_mode(mode)
                    if forecast:
                        forecast = PointerForecast()
                elif ord("1") <= key <= ord("4"):
                    practice.set_mode(key - ord("1"))
                    mouse = cursor()
                    if forecast:
                        forecast.update(None, now)
                elif key in (ord("p"), ord("P")):
                    forecast = None if forecast else PointerForecast()
                elif key in (ord("a"), ord("A"), ord("m"), ord("M")):
                    practice.cancel()
                    mouse = cursor()
                    if forecast:
                        forecast.update(None, now)
                    if key in (ord("a"), ord("A")):
                        paused = False
                        capture = GuidedCapture()
                    elif classifier is None:
                        practice.message = "Entrainez le SVM avec A avant de changer de methode."
                    else:
                        learned = not learned
                        practice.message = "Methode changee. Ouvrez la main."
                elif key in (ord("s"), ord("S")) and classifier:
                    try:
                        classifier.save()
                        practice.message = "Profil local enregistre (mesures uniquement)."
                    except OSError:
                        practice.message = "Ecriture impossible. Le profil reste actif en memoire."
                elif key == 32:
                    paused = not paused
                    practice.cancel()
                    mouse = cursor()
                    practice.message = "Controle en pause" if paused else "Ouvrez la main pour reprendre."
            if desktop:
                from windows_hands import run_windows_hands
                cv2.destroyWindow(title)
                print("GhostDesk pilote maintenant Windows. Echap : quitter.", flush=True)
                run_windows_hands(camera, tracker, landmarks)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
