"""Probe injected into the user's program by `cuda-anything scan` and `cuda-anything record`.

Standard library only. Profiling works on Python 3.9+, recording needs 3.12+.

profile mode: run cProfile for the whole process and save the stats on exit.
record mode:  save real calls of one function (arguments, return value, in-place
              effects, time) so a port can be replayed against them later.
"""

import atexit
import hashlib
import json
import os
import pickle
import random
import sys
import threading
import time

MODE = os.environ.get("CUDA_ANYTHING_MODE", "")
OUT = os.environ.get("CUDA_ANYTHING_OUT", "")

CO_VARARGS = 0x04
CO_VARKEYWORDS = 0x08


# --------------------------------------------------------------------------
# profile mode
# --------------------------------------------------------------------------

def _install_profile():
    import cProfile

    profiler = cProfile.Profile()
    started = time.perf_counter()

    def finish():
        profiler.disable()
        try:
            profiler.dump_stats(os.path.join(OUT, "%d.pstats" % os.getpid()))
            with open(os.path.join(OUT, "%d.json" % os.getpid()), "w") as handle:
                json.dump({"seconds": time.perf_counter() - started, "argv": sys.argv}, handle)
        except Exception:
            pass

    atexit.register(finish)
    profiler.enable()


# --------------------------------------------------------------------------
# record mode
# --------------------------------------------------------------------------

class Recorder(object):
    def __init__(self):
        self.file = os.path.realpath(os.environ["CUDA_ANYTHING_TARGET_FILE"])
        self.qualname = os.environ["CUDA_ANYTHING_TARGET_QUALNAME"]
        self.max_cases = int(os.environ.get("CUDA_ANYTHING_MAX_CASES", "200"))
        self.max_bytes = int(os.environ.get("CUDA_ANYTHING_MAX_BYTES", str(256 * 1024 * 1024)))
        self.budget = int(os.environ.get("CUDA_ANYTHING_MAX_TOTAL_BYTES", str(2 * 1024 * 1024 * 1024)))
        self.written = {}  # slot -> bytes on disk
        self.cases_dir = os.path.join(OUT, "cases")
        os.makedirs(self.cases_dir, exist_ok=True)
        self.lock = threading.Lock()
        self.local = threading.local()
        self.rng = random.Random(0)
        self.calls = 0
        self.seconds = 0.0
        self.skipped = {}
        self.slots = {}  # slot -> digest of the inputs stored there
        self.digests = set()
        self.code = None
        self.matched = {}
        self.signature = None

    # ---- matching ----
    def is_target(self, code):
        hit = self.matched.get(code)
        if hit is None:
            name = getattr(code, "co_qualname", code.co_name)
            hit = name == self.qualname and os.path.realpath(code.co_filename) == self.file
            self.matched[code] = hit
            if hit and self.code is None:
                self.code = code
                self.signature = _signature(code)
        return hit

    # ---- events ----
    def start(self, frame):
        stack = getattr(self.local, "stack", None)
        if stack is None:
            stack = self.local.stack = []
        if stack:  # only the outermost call of a recursion is a case
            stack.append(None)
            return
        with self.lock:
            index = self.calls
            self.calls += 1
            if index < self.max_cases:
                slot = index
            else:
                slot = self.rng.randint(0, index)
                if slot >= self.max_cases:
                    slot = None
        pending = {"slot": slot, "index": index}
        if slot is not None:
            try:
                names = [name for _, name in self.signature]
                objects = {name: frame.f_locals[name] for name in names}
                blob = pickle.dumps(objects, protocol=4)
                if len(blob) > self.max_bytes:
                    raise ValueError("too large")
                pending["objects"] = objects
                pending["args"] = blob
            except Exception as error:
                self._skip(type(error).__name__)
                pending["slot"] = None
        pending["t0"] = time.perf_counter()
        stack.append(pending)

    def finish(self, retval, raised=False):
        stack = getattr(self.local, "stack", None)
        if not stack:
            return
        pending = stack.pop()
        if pending is None:
            return
        elapsed = time.perf_counter() - pending["t0"]
        with self.lock:
            self.seconds += elapsed
        if raised or pending.get("slot") is None:
            if raised and pending.get("slot") is not None:
                self._skip("raised")
            return
        try:
            ret = pickle.dumps(retval, protocol=4)
            after = pickle.dumps(pending["objects"], protocol=4)
            digest = hashlib.sha256(pending["args"]).hexdigest()
            size = len(pending["args"]) + len(ret) + (len(after) if after != pending["args"] else 0)
            with self.lock:
                if digest in self.digests:
                    self.skipped["duplicate input"] = self.skipped.get("duplicate input", 0) + 1
                    return
                if len(ret) > self.max_bytes:
                    self.skipped["return value too large"] = self.skipped.get("return value too large", 0) + 1
                    return
                used = sum(self.written.values()) - self.written.get(pending["slot"], 0)
                if used + size > self.budget:
                    self.skipped["disk budget reached"] = self.skipped.get("disk budget reached", 0) + 1
                    return
                self.written[pending["slot"]] = size
                old = self.slots.get(pending["slot"])
                if old:
                    self.digests.discard(old)
                self.slots[pending["slot"]] = digest
                self.digests.add(digest)
            case = {
                "v": 1,
                "index": pending["index"],
                "signature": self.signature,
                "args": pending["args"],
                "ret": ret,
                "after": after if after != pending["args"] else None,
                "seconds": elapsed,
                "nbytes": _nbytes(pending["objects"]),
            }
            path = os.path.join(self.cases_dir, "%04d.pkl" % pending["slot"])
            temporary = "%s.%d.tmp" % (path, threading.get_ident())
            with open(temporary, "wb") as handle:
                pickle.dump(case, handle, protocol=4)
            with self.lock:  # two threads can draw the same slot: the last complete file wins
                os.replace(temporary, path)
        except Exception as error:
            self._skip(type(error).__name__)

    def _skip(self, why):
        with self.lock:
            self.skipped[why] = self.skipped.get(why, 0) + 1

    def summary(self):
        try:
            with open(os.path.join(OUT, "record-%d.json" % os.getpid()), "w") as handle:
                json.dump(
                    {
                        "found": self.code is not None,
                        "calls": self.calls,
                        "seconds": self.seconds,
                        "saved": len(self.slots),
                        "skipped": self.skipped,
                        "firstlineno": self.code.co_firstlineno if self.code else None,
                    },
                    handle,
                )
        except Exception:
            pass


def _signature(code):
    """[(kind, name)] in call order. kind: pos, var, kw, varkw."""
    names = code.co_varnames
    npos = code.co_argcount
    nkw = code.co_kwonlyargcount
    out = [("pos", name) for name in names[:npos]]
    cursor = npos + nkw
    if code.co_flags & CO_VARARGS:
        out.append(("var", names[cursor]))
        cursor += 1
    out.extend(("kw", name) for name in names[npos : npos + nkw])
    if code.co_flags & CO_VARKEYWORDS:
        out.append(("varkw", names[cursor]))
    return out


def _nbytes(value, depth=0):
    size = getattr(value, "nbytes", None)
    if isinstance(size, int):
        return size
    if depth > 4:
        return 0
    if isinstance(value, dict):
        return sum(_nbytes(item, depth + 1) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_nbytes(item, depth + 1) for item in value)
    return 0


def _install_record():
    recorder = Recorder()
    atexit.register(recorder.summary)
    monitoring = getattr(sys, "monitoring", None)
    if monitoring is not None:
        tool = monitoring.PROFILER_ID
        monitoring.use_tool_id(tool, "cuda-anything")
        events = monitoring.events

        def on_start(code, offset):
            if not recorder.is_target(code):
                return monitoring.DISABLE
            recorder.start(sys._getframe(1))

        def on_return(code, offset, retval):
            if not recorder.is_target(code):
                return monitoring.DISABLE
            recorder.finish(retval)

        def on_unwind(code, offset, exception):
            if recorder.is_target(code):
                recorder.finish(None, raised=True)

        monitoring.register_callback(tool, events.PY_START, on_start)
        monitoring.register_callback(tool, events.PY_RETURN, on_return)
        monitoring.register_callback(tool, events.PY_UNWIND, on_unwind)
        monitoring.set_events(tool, events.PY_START | events.PY_RETURN | events.PY_UNWIND)
        return

    raise RuntimeError("recording needs Python 3.12 or newer (it uses sys.monitoring)")


def install():
    if not OUT or getattr(sys, "_cuda_anything_probe", False):
        return
    sys._cuda_anything_probe = True
    os.makedirs(OUT, exist_ok=True)
    if MODE == "profile":
        _install_profile()
    elif MODE == "record":
        _install_record()
