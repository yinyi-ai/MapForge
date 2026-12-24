"""One local MapForge server per desktop user. Never persist the login URL."""
import errno
import os
from pathlib import Path
import tempfile
import threading
import time


class Instance:
    def __init__(self, directory=None):
        if directory is None:
            # Windows uses a per-user temp directory. Unix /tmp may be shared.
            key = 'MapForge' if os.name == 'nt' else 'MapForge-' + str(os.getuid())
            directory = Path(tempfile.gettempdir()) / key
        path = Path(directory)
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = path / 'service.lock'
        self.signal = path / 'open.request'
        self.file = None

    def acquire(self, reopen=True):
        # The OS releases the lock on crash. A leftover file never implies a
        # live server. Only the holder knows its URL and launches the browser.
        f = self.path.open('a+b')
        f.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            f.close()
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            if reopen:
                self.signal.touch()
            return False
        self.file = f
        return True

    def requested(self):
        try:
            self.signal.unlink()
            return True
        except (FileNotFoundError, PermissionError):
            return False

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None


class Lifetime:
    # Hidden tabs may only run timers once a minute. Explicit page closes use
    # a short grace period, while a lost heartbeat has a longer timeout.
    GRACE = 15
    STALE = 180

    def __init__(self, auto=True, clock=time.monotonic):
        self.lock = threading.Lock()
        self.auto = auto
        self.clock = clock
        self.pages = {}
        self.deadline = clock() + self.STALE
        self.active = 0
        self.closing = False

    def opening(self):
        with self.lock:
            self.deadline = self.clock() + self.STALE

    def page(self, key, closed):
        with self.lock:
            now = self.clock()
            if closed:
                self.pages.pop(key, None)
            else:
                self.pages[key] = now
            self.deadline = now + self.GRACE

    def begin(self):
        with self.lock:
            if self.closing:
                return False
            self.active += 1
            return True

    def end(self):
        with self.lock:
            self.active -= 1

    def quit(self, busy):
        with self.lock:
            if busy.locked() or self.active > 1:
                return False
            self.closing = True
            return True

    def finished(self, busy):
        with self.lock:
            now = self.clock()
            if busy.locked() or self.active:
                self.deadline = max(self.deadline, now + self.GRACE)
                return False
            if self.closing:
                return True
            if not self.auto:
                return False
            self.pages = {k:t for k,t in self.pages.items() if now-t < self.STALE}
            if self.pages or now < self.deadline:
                return False
            self.closing = True
            return True
