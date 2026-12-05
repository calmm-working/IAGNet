"""Keep only one heavy model on the (4 GB) GPU at a time."""

from __future__ import annotations

import gc
from contextlib import contextmanager
from typing import Any, Iterator


def free_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _module_device(m: Any):
    try:
        return next(m.parameters()).device
    except (StopIteration, AttributeError):
        return None


@contextmanager
def gpu_exclusive(*models: Any) -> Iterator[None]:
    """Move ``models`` (torch modules, ``None`` ignored) to CPU, free VRAM, restore on exit."""
    saved = []
    for m in models:
        if m is None:
            continue
        dev = _module_device(m)
        if dev is not None and dev.type == "cuda":
            m.to("cpu")
        saved.append((m, dev))
    free_cuda()
    try:
        yield
    finally:
        free_cuda()
        for m, dev in saved:
            if dev is not None and dev.type == "cuda":
                m.to(dev)
