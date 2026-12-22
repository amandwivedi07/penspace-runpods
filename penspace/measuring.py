"""Measure many clips at once.

headings.measure takes ~0.45 s a sentence (pitch tracking, all CPU), and a
chapter has ~30 sentences measured twice. Next to VoxCPM2's own speed that was
a sixth of a chapter; next to Nano-vLLM it would be most of it. Processes, not
threads: the pitch tracker holds the GIL.
"""

from __future__ import annotations

import logging
import multiprocessing
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import List, Optional, Sequence

from . import headings

log = logging.getLogger(__name__)


def _one(clip: tuple):
    return headings.measure(*clip)


class Measurer:
    """Voices of [(wav, sample_rate, text)], in order. [workers] < 2 measures
    in this process. Shared by a worker's lanes."""

    def __init__(self, workers: int = 0):
        self.workers = workers
        self._pool: Optional[ProcessPoolExecutor] = None
        self._lock = threading.Lock()

    def _get(self) -> ProcessPoolExecutor:
        with self._lock:
            if self._pool is None:
                # spawn: forking a process that holds a CUDA context is unsafe.
                self._pool = ProcessPoolExecutor(
                    self.workers, mp_context=multiprocessing.get_context("spawn"))
            return self._pool

    def __call__(self, clips: Sequence[tuple]) -> List[Optional[headings.Voice]]:
        clips = list(clips)
        if self.workers < 2 or len(clips) < 2:
            return [_one(c) for c in clips]
        pool = self._get()
        try:
            return list(pool.map(_one, clips))
        except BrokenProcessPool:
            # A measuring process was killed. The chapter is fine: measure
            # here, and start a new pool for the next one.
            log.warning("measuring processes died; measuring this batch in-process")
            with self._lock:
                if self._pool is pool:
                    self._pool = None
            return [_one(c) for c in clips]
