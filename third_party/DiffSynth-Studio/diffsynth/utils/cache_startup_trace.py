"""Bounded, opt-in startup timing and stack traces for cache workers."""
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import atexit
import faulthandler
import os
import time

_file = None
_counts = {}


def log(message):
    line = f"CACHE_STARTUP time={time.strftime('%Y-%m-%dT%H:%M:%S%z')} rank={os.environ.get('RANK', '0')} {message}"
    print(line, flush=True)
    if _file is not None:
        _file.write(line + "\n")
        _file.flush()


def start(output_path, accelerator):
    global _file
    if os.environ.get("H3_CACHE_STARTUP_TRACE", "0") != "1":
        return
    root = Path(output_path).parent / "startup-traces"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{time.strftime('%Y%m%d-%H%M%S')}-rank{accelerator.process_index}-pid{os.getpid()}.log"
    _file = path.open("w", buffering=1)
    faulthandler.dump_traceback_later(120, repeat=True, file=_file)
    atexit.register(finish)
    log(f"trace_file={path} device={accelerator.device} "
        f"dynamo_backend={accelerator.state.dynamo_plugin.backend} "
        f"mixed_precision={accelerator.mixed_precision}")
    import torch
    if accelerator.device.type == "cuda":
        log(f"hardware={torch.cuda.get_device_name(accelerator.device)} torch={torch.__version__}")


def finish(saved=False):
    global _file
    if _file is not None:
        faulthandler.cancel_dump_traceback_later()
        log("first_cache_saved; startup tracing finished" if saved else "process_exit; startup tracing finished")
        _file.close()
        _file = None


@contextmanager
def phase(name, limit=2):
    count = _counts.get(name, 0)
    active = _file is not None and count < limit
    if active:
        _counts[name] = count + 1
        started = time.monotonic()
        log(f"phase={name} call={count+1} begin")
    try:
        yield
    finally:
        if active:
            log(f"phase={name} call={count+1} end elapsed_s={time.monotonic()-started:.3f}")


def trace_calls(name):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with phase(name):
                return function(*args, **kwargs)
        return wrapped
    return decorate


def batches(dataloader):
    with phase("dataloader_iter"):
        iterator = iter(dataloader)
    while True:
        try:
            with phase("fetch_batch"):
                batch = next(iterator)
        except StopIteration:
            return
        yield batch
