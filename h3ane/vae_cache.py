"""Own the 36 fixed Core ML slots for a bounded, serial decode session."""

from contextlib import contextmanager
from threading import Lock

# At decode entry the four-segment MLX workspace peaks near 2.6 GiB.
# Budget an additional 36 x 96 MiB of FP16 weights and a safety margin.
MIN_AVAILABLE_GIB = 6.5
_slots = Lock()


class Session:
    def __init__(self, api, retain):
        self.api = api
        self.retain = retain
        self.loaded = set()
        self.loads = 0
        self.hits = 0
        self._busy = Lock()
        self._closed = False

    def load(self, index):
        if self._closed or not self._busy.locked() or not 0 <= index < 36:
            raise RuntimeError("Inactive VAE cache or invalid layer")
        if index in self.loaded:
            self.hits += 1
            return 0.0
        seconds = self.api.load(index)
        self.loaded.add(index)
        self.loads += 1
        return seconds

    def finished(self, index):
        # Called after prediction and result assembly. A single loader thread
        # may already be preparing the next layer, in a different slot.
        if not self.retain:
            self.api.api.unload(index)
            self.loaded.remove(index)

    def clear(self):
        for i in sorted(self.loaded):
            self.api.api.unload(i)
        self.loaded.clear()

    @contextmanager
    def use(self):
        if self._closed or not self._busy.acquire(blocking=False):
            raise RuntimeError("VAE cache is closed or already in use")
        try:
            yield self
        except BaseException:
            self.clear()
            raise
        finally:
            self._busy.release()


@contextmanager
def model_session(*, retain=True, factory=None):
    """No global daemon. Always unload before another session takes ownership."""
    if not _slots.acquire(blocking=False):
        raise RuntimeError("VAE slots are already owned by another session")
    try:
        if factory is None:
            from .native import Split

            factory = Split
        session = Session(factory(), retain)
        try:
            yield session
        finally:
            session._closed = True
            session.clear()
    finally:
        _slots.release()
