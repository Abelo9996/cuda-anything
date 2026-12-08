"""Loaded automatically by Python when cuda-anything puts this directory on PYTHONPATH."""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))

try:
    import cuda_anything_probe

    cuda_anything_probe.install()
except Exception as error:  # the app must still run if the probe cannot start
    sys.stderr.write("cuda-anything: probe did not start: %r\n" % (error,))

# Hand over to the project's own sitecustomize, if it has one.
try:
    from importlib.machinery import PathFinder

    _rest = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _here]
    _spec = PathFinder.find_spec("sitecustomize", _rest)
    if _spec is not None and _spec.loader is not None:
        from importlib.util import module_from_spec

        _module = module_from_spec(_spec)
        _spec.loader.exec_module(_module)
except Exception:
    pass
