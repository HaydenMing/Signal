"""Run independent search batches in separate CPU processes."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from multiprocessing import get_context
import random


_play = None


def _init_worker(factory, args):
    import torch

    torch.set_num_threads(1)
    global _play
    _play = factory(args)


def _run_batch(job):
    count, seed = job
    return _play(count, random.Random(seed))


def search_batches(args, *, total, batch_size, factory):
    rng = random.Random(args.seed)
    jobs = ((min(batch_size, total - start), rng.getrandbits(64))
            for start in range(0, total, batch_size))
    workers = min(args.search_workers, (total + batch_size - 1) // batch_size)
    if workers == 1:
        play = factory(args)
        for count, seed in jobs:
            yield play(count, random.Random(seed))
        return

    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=_init_worker, initargs=(factory, args)) as executor:
        pending = deque(executor.submit(_run_batch, job) for job in islice(jobs, workers * 2))
        while pending:
            result = pending.popleft().result()
            job = next(jobs, None)
            if job is not None:
                pending.append(executor.submit(_run_batch, job))
            yield result
