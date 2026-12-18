import gc
import time
import torch


def discard_crq_engine(decoder, holders, key):
    old = holders.pop(key, None)
    if getattr(decoder, "_native_engine", None) is old:
        decoder._native_engine = None
    if old is not None:
        old.graph = None
    del old
    gc.collect()


def release_idle_cache(threshold_gib=2.0):
    start = time.perf_counter()
    idle = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    released = idle >= threshold_gib * 1024**3
    if released:
        torch.cuda.empty_cache()
    return dict(idle_bytes=idle, released=released, seconds=time.perf_counter() - start)
