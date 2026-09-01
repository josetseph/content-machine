"""Best-effort release of Python + GPU/unified memory after heavy model use."""

from __future__ import annotations

import gc


def release_accelerator_memory() -> None:
    """Run GC and empty CUDA/MPS caches when safe (no-op if torch absent).

    On Apple Silicon, calling ``torch.mps.empty_cache()`` before the MPS runtime
    has been initialized can segfault in some PyTorch builds — only flush when
    the driver reports allocated memory.
    """
    gc.collect()

    # MLX holds a unified-memory buffer cache between runs; drop it first.
    try:
        import mlx.core as mx

        clear = getattr(mx, "clear_cache", None) or getattr(
            getattr(mx, "metal", None), "clear_cache", None
        )
        if clear is not None:
            clear()
    except Exception:
        pass

    try:
        import torch
    except ImportError:
        return

    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    try:
        mps = getattr(torch, "mps", None)
        backends = getattr(torch, "backends", None)
        backends_mps = getattr(backends, "mps", None) if backends is not None else None
        if mps is None or backends_mps is None or not backends_mps.is_available():
            return
        try:
            allocated = int(mps.driver_allocated_memory())
        except Exception:
            return
        if allocated > 0:
            mps.empty_cache()
    except Exception:
        pass
