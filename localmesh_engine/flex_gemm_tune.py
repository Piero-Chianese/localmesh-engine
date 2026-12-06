"""
Tame FlexGEMM's persistent Triton autotuner overhead on first-time voxel shapes.

Without coarse size bucketing and trimmed candidate sets, every new power-of-2
voxel count (LOGN/LOGM) triggers nested SPLITK + Triton config benchmarks
across dozens of sparse conv layers and synchronously fsyncs the multi-megabyte
JSON cache on every miss.
"""

from __future__ import annotations

import atexit
import logging
import os
import re
import threading
import time

log = logging.getLogger("localmesh_engine")

_INSTALLED = False
_BUCKET_KEYS = ("LOGN", "LOGM")
_POW2_RE = re.compile(r"2\^(\d+)")

# Preferred representative (B1, B2, BK) tuples for 8-config spconv tables.
# Pre-Ampere (sm < 80, 64KB SMEM/registers per SM) spills heavily on 128x128
# tiles during compile and runtime, whereas 64x32 / 32x64 stay fast and compact.
_PREFERRED_SPCONV_SHAPES_TURING = (
    (64, 32, 32),
    (32, 64, 32),
)
_PREFERRED_SPCONV_SHAPES_DEFAULT = (
    (128, 128, 32),
    (64, 128, 32),
    (64, 32, 32),
)


def _is_pre_ampere() -> bool:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_capability(torch.cuda.current_device())[0] < 8
    except Exception:
        pass
    return False


def _bucket_log2(value: int) -> int:
    """Collapse fine power-of-two voxel counts into 3 coarse buckets."""
    if value <= 10:
        return 10
    if value <= 14:
        return 13
    return 16


def _bucket_pow2_key(key: str) -> str:
    return _POW2_RE.sub(lambda m: f"2^{_bucket_log2(int(m.group(1)))}", key)


def _bucket_triton_inputs(arg_names, args, kwargs):
    args_list = None
    for idx, name in enumerate(arg_names):
        if name in _BUCKET_KEYS and idx < len(args) and isinstance(args[idx], int):
            if args_list is None:
                args_list = list(args)
            args_list[idx] = _bucket_log2(args[idx])
    new_args = tuple(args_list) if args_list is not None else args

    if any(k in kwargs and isinstance(kwargs[k], int) for k in _BUCKET_KEYS):
        new_kwargs = dict(kwargs)
        for k in _BUCKET_KEYS:
            if k in new_kwargs and isinstance(new_kwargs[k], int):
                new_kwargs[k] = _bucket_log2(new_kwargs[k])
    else:
        new_kwargs = kwargs
    return new_args, new_kwargs


def _select_triton_configs(configs, preferred_spconv_shapes):
    if len(configs) <= 2:
        return configs
    by_spconv_shape = {
        (cfg.kwargs.get("B1"), cfg.kwargs.get("B2"), cfg.kwargs.get("BK")): cfg
        for cfg in configs
        if "B1" in cfg.kwargs and "B2" in cfg.kwargs and "BK" in cfg.kwargs
    }
    if len(by_spconv_shape) == len(configs):
        picked = [by_spconv_shape[s] for s in preferred_spconv_shapes if s in by_spconv_shape]
        if picked:
            return picked
    return [configs[len(configs) // 3], configs[(2 * len(configs)) // 3]]


def install() -> bool:
    """Install coarse bucketing, small config sets, fast benching, and cache debouncing."""
    global _INSTALLED
    if _INSTALLED:
        return False
    if os.environ.get("LOCALMESH_FAST_FLEXGEMM", "1") == "0":
        return False

    try:
        import torch
        import flex_gemm.utils.autotuner as at
    except Exception as exc:
        log.debug("flex_gemm_tune skipped: %s", exc)
        return False

    preferred_shapes = (
        _PREFERRED_SPCONV_SHAPES_TURING if _is_pre_ampere() else _PREFERRED_SPCONV_SHAPES_DEFAULT
    )
    orig_triton_run = at.TritonPersistentCacheAutotuner.run
    orig_triton_prune = at.TritonPersistentCacheAutotuner.prune_configs
    orig_pc_call = at.PersistentCacheAutoTuner.__call__
    orig_save_cache = at.save_autotune_cache

    def fast_do_bench(kernel_call, quantiles=None):
        kernel_call()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        kernel_call()
        kernel_call()
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end) * 0.5
        return [ms, ms, ms]

    # Patch TritonPersistentCacheAutotuner: coarse LOGN/LOGM, 2 configs on sm<80, fast bench.
    def _patched_triton_run(self, *args, **kwargs):
        if getattr(self, "_do_bench", None) is None:
            self._do_bench = fast_do_bench
            self.__dict__.pop("do_bench", None)
        b_args, b_kwargs = _bucket_triton_inputs(self.arg_names, args, kwargs)
        return orig_triton_run(self, *b_args, **b_kwargs)

    def _patched_triton_prune(self, kwargs):
        pruned = orig_triton_prune(self, kwargs)
        return _select_triton_configs(pruned, preferred_shapes)

    at.TritonPersistentCacheAutotuner.run = _patched_triton_run
    at.TritonPersistentCacheAutotuner.prune_configs = _patched_triton_prune

    # Patch PersistentCacheAutoTuner (e.g. SPLITK selector): bucket 2^k, pick smallest valid SPLITK.
    # Leaving 1 config triggers PC._benchmark's single-config fast path and avoids compiling _splitk kernels
    # separately whenever SPLITK=1 already saturates SMs.
    def _patched_pc_call(self, *args, **kwargs):
        if self.warmup > 1:
            self.warmup = 1
        if self.runs > 2:
            self.runs = 2
        if self.key_fn is not None and not getattr(self.key_fn, "_localmesh_bucketed", False):
            orig_key_fn = self.key_fn

            def _bucketed_key_fn(*a, **kw):
                res = orig_key_fn(*a, **kw)
                return _bucket_pow2_key(res) if isinstance(res, str) else res

            _bucketed_key_fn._localmesh_bucketed = True
            self.key_fn = _bucketed_key_fn
        if self.config_fn is not None and not getattr(self.config_fn, "_localmesh_capped", False):
            orig_config_fn = self.config_fn

            def _capped_config_fn(*a, **kw):
                cfgs = orig_config_fn(*a, **kw)
                return cfgs[:1] if len(cfgs) > 1 else cfgs

            _capped_config_fn._localmesh_capped = True
            self.config_fn = _capped_config_fn
        elif self.configs is not None and len(self.configs) > 1:
            self.configs = self.configs[:1]
        return orig_pc_call(self, *args, **kwargs)

    at.PersistentCacheAutoTuner.__call__ = _patched_pc_call

    # Debounce persistent autotune cache writes so fsync does not block every miss.
    state = {"misses": 0, "last_save": time.monotonic(), "dirty": False}
    lock = threading.Lock()

    def _flush_cache(path=None):
        with lock:
            if not state["dirty"] and path is None:
                return
            state["misses"] = 0
            state["last_save"] = time.monotonic()
            state["dirty"] = False
        orig_save_cache(path)

    def _debounced_save_cache(path=None):
        if path is not None:
            _flush_cache(path)
            return
        should_flush = False
        with lock:
            state["dirty"] = True
            state["misses"] += 1
            now = time.monotonic()
            if state["misses"] >= 15 or (now - state["last_save"]) >= 15.0:
                state["misses"] = 0
                state["last_save"] = now
                state["dirty"] = False
                should_flush = True
        if should_flush:
            orig_save_cache()

    at.save_autotune_cache = _debounced_save_cache
    atexit.register(_flush_cache)

    _INSTALLED = True
    log.info("patched FlexGEMM autotuner (LOGN buckets {10,13,16}, <=%d spconv configs, single split-K)", len(preferred_shapes))
    return True
