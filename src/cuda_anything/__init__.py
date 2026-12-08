"""cuda-anything: move slow CPU code onto the GPU, one function at a time, checked against the original."""

__version__ = "0.3.0"

from .dispatch import activate, status  # noqa: E402,F401
