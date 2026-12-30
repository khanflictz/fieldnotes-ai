"""Keeps long unattended reads safe: rest when hot, wait when very hot, unplugged, offline or low on space, then carry on alone.
macOS keeps its own heat protection. This only gives it less to do."""

import ctypes
import socket
import subprocess
import threading
import time
import core

NAMES = ["normal", "warm", "hot", "very hot"]  # what ProcessInfo calls nominal, fair, serious, critical
_c, _token = ctypes.CDLL(None), ctypes.c_int(-1)


def heat():
    """The heat level macOS itself reports, 0 to 3."""
    if _token.value < 0 and _c.notify_register_check(b"com.apple.system.thermalpressurelevel", ctypes.byref(_token)):
        return 0
    v = ctypes.c_uint64(0)
    _c.notify_get_state(_token, ctypes.byref(v))
    return min(3, v.value)


def plugged_in():
    r = subprocess.run(["/usr/bin/pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return "Battery Power" not in r


def online():
    try:
        socket.create_connection(("www.icloud.com", 443), 6).close()
        return True
    except OSError:
        return False


class Guard:
    """`hold` says why the read must stop now. It stays set until rest() has seen the reason go away."""

    def __init__(self, reserve_gb, every=5, calm=30):
        self.reserve, self.every, self.calm = reserve_gb, every, calm
        self.hold, self.slow, self.hottest = None, False, 0
        self.seconds = [0.0] * 4
        self.waits = []
        self.offline = False
        self.end = threading.Event()
        self.hold = self.why()
        threading.Thread(target=self._watch, daemon=True).start()

    def why(self, resting=False):
        """The first reason to wait, or None. Starting again asks for a little more than stopping did, so it does not flicker."""
        h = heat()
        self.hottest = max(self.hottest, h)
        self.slow = h == 2
        if h >= (2 if resting else 3):
            return "Waiting for the Mac to cool down"
        if not plugged_in():
            return "Waiting for the charger"
        if core.free_gb() < self.reserve + (2 if resting else 0):
            return f"Waiting for free space. Fieldnotes always leaves {self.reserve} GB free"
        if self.offline:
            self.offline = not online()
            if self.offline:
                return "Waiting for the internet"
        return None

    def _watch(self):
        t = time.time()
        while not self.end.wait(self.every):
            h = heat()
            now = time.time()
            self.seconds[h] += now - t
            t = now
            if not self.hold:
                self.hold = self.why()

    def rest(self, stop, say):
        """Wait until all is well. Returns False if the person pressed Pause or Cancel meanwhile."""
        t0, first, good = time.time(), self.hold, None
        while not stop.is_set():
            w = self.why(resting=True)
            if w:
                say(w)
                good = None
            else:
                good = good or time.time()
                if time.time() - good >= (self.calm if first and "cool" in first else 0):
                    break
            stop.wait(min(self.every, 5))
        self.waits.append(dict(why=first, at=round(t0), seconds=round(time.time() - t0)))
        self.hold = None
        return not stop.is_set()

    def report(self):
        return dict(
            heat=NAMES[heat()],
            hottest=NAMES[self.hottest],
            seconds={n: round(s) for n, s in zip(NAMES, self.seconds) if s},
            waits=self.waits[-50:],
        )

    def close(self):
        self.end.set()
