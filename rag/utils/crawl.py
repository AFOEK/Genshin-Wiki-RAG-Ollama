import threading
import time

from contextlib import ExitStack, contextmanager, nullcontext

class SharedRateLimiter:
    def __init__(self, interval_s: float):
        self.interval_s = max(0.0, float(interval_s))
        self.lock = threading.Lock()
        self.next_allowed = 0.0

    @contextmanager
    def slot(self, semaphore=None):
        with ExitStack() as active:
            with self.lock:
                delay = self.next_allowed - time.monotonic()
                if delay > 0:
                    time.sleep(delay)

                if semaphore is not None:
                    active.enter_context(semaphore)

                self.next_allowed = (time.monotonic() + self.interval_s)

            yield

    def wait(self) -> None:
        with self.slot():
            pass

def limited_get(session, url: str, *, semaphore=None, rate_limiter: SharedRateLimiter | None = None, **kwargs):
    if rate_limiter is not None:
        slot = rate_limiter.slot(semaphore)
    elif semaphore is not None:
        slot = semaphore
    else:
        slot = nullcontext()
    with slot:
        return session.get(url, **kwargs)