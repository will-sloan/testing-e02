"""Flushed stage messages and periodic heartbeats without transcript content."""
import threading
import time


class Progress:
    def __init__(self, label, total=None, interval=30):
        self.label = label
        self.total = total
        self.interval = interval
        self.completed = 0
        self.detail = ''
        self.stop = threading.Event()

    def __enter__(self):
        self.started = time.monotonic()
        self.report('Starting')
        self.thread = threading.Thread(target=self.heartbeat, daemon=True)
        self.thread.start()
        return self

    def update(self, completed, detail=''):
        self.completed = completed
        self.detail = detail

    def report(self, status):
        count = f' | {self.completed:,}/{self.total:,} completed' if self.total is not None else ''
        detail = f' | {self.detail}' if self.detail else ''
        print(f'[{self.label}] {status}{count}{detail} | '
              f'{time.monotonic() - self.started:.0f}s elapsed', flush=True)

    def heartbeat(self):
        while not self.stop.wait(self.interval):
            self.report('Still running')

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop.set()
        self.thread.join()
        self.report('Failed/interrupted' if exc_type else 'Finished')
