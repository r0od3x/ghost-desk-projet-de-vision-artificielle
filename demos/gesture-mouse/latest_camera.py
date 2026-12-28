"""Camera reader that always hands over the newest frame, never a queued one."""

from threading import Condition, Thread
from time import perf_counter

import cv2


class LatestCamera:
    """Same read/isOpened/release calls as cv2.VideoCapture."""

    def __init__(self, source, timeout=5.0):
        self.capture = cv2.VideoCapture(source) if isinstance(source, int) else source
        self.timeout = timeout
        self.ready = Condition()
        self.frame = None
        self.running = self.capture.isOpened()
        self.thread = Thread(target=self._loop, daemon=True)
        if self.running:
            self.thread.start()

    def _loop(self):
        while self.running:
            try:
                ok, frame = self.capture.read()
            except cv2.error:
                ok, frame = False, None
            with self.ready:
                if not ok:
                    self.running = False
                else:
                    self.frame = frame
                self.ready.notify_all()

    @property
    def waiting(self):
        """A new frame, or the end of the stream, is ready to be read."""
        return self.frame is not None or not self.running

    def isOpened(self):
        return self.capture.isOpened()

    def read(self):
        """Wait for a frame that was not returned before."""
        with self.ready:
            self.ready.wait_for(lambda: self.frame is not None or not self.running, self.timeout)
            frame, self.frame = self.frame, None
        return frame is not None, frame

    def release(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=2)
        self.capture.release()


class HandStream:
    """Tracks hands in its own thread, so that the caller can move the cursor meanwhile."""

    def __init__(self, camera, tracker, detect):
        self.camera, self.tracker, self.detect = camera, tracker, detect
        self.result = self.error = None
        self.running = True
        self.thread = Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        stamp = -1
        try:
            while self.running:
                ok, frame = self.camera.read()
                now = perf_counter()
                if not ok:
                    break
                stamp = max(stamp + 1, int(now * 1000))
                frame = cv2.flip(frame, 1)
                hands = self.detect(self.tracker, frame, stamp)
                self.result = (now, frame.shape[1] / frame.shape[0], hands, frame)
        except Exception as error:      # shown to the caller, which releases the mouse button
            self.error = error
        self.running = False

    def poll(self):
        """The newest result, once, or None."""
        result, self.result = self.result, None
        return result

    def stop(self):
        self.running = False
        self.thread.join(timeout=6)
