"""Request-local, exclusive wall-clock timings; no prompts or document text logged."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from time import perf_counter

_current = ContextVar('rag_timings', default=None)


class Recorder:
    def __init__(self):
        self.started = perf_counter()
        self.rows = {}
        self.stack = []

    def result(self):
        total = perf_counter() - self.started
        stages = [{'name': name, 'seconds': round(row[0], 6), 'calls': row[1]}
                  for name, row in self.rows.items()]
        measured = sum(row[0] for row in self.rows.values())
        return {'total_seconds': round(total, 6), 'stages': stages,
                'other_seconds': round(max(0, total - measured), 6)}


@contextmanager
def capture():
    recorder = Recorder()
    token = _current.set(recorder)
    try:
        yield recorder
    finally:
        _current.reset(token)


@contextmanager
def stage(name):
    recorder = _current.get()
    if recorder is None:
        yield
        return
    recorder.rows.setdefault(name, [0.0, 0])
    frame = [perf_counter(), 0.0]
    recorder.stack.append(frame)
    try:
        yield
    finally:
        elapsed = perf_counter() - frame[0]
        recorder.stack.pop()
        recorder.rows[name][0] += max(0, elapsed - frame[1])
        recorder.rows[name][1] += 1
        if recorder.stack:
            recorder.stack[-1][1] += elapsed


def timed(name):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            with stage(name):
                return fn(*args, **kwargs)
        return wrapped
    return decorate
