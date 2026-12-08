"""Recorded calls: load them and replay them."""

from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional


@dataclass
class Case:
    path: Path
    index: int
    signature: list
    args_blob: bytes
    ret_blob: bytes
    after_blob: Optional[bytes]
    seconds: float
    nbytes: int

    @property
    def name(self) -> str:
        return self.path.stem

    @property
    def mutates(self) -> bool:
        return self.after_blob is not None

    def fresh_args(self) -> dict:
        """A new copy of the arguments every time, so one replay cannot leak into the next."""
        return pickle.loads(self.args_blob)

    def expected_return(self) -> Any:
        return pickle.loads(self.ret_blob)

    def expected_after(self) -> dict:
        return pickle.loads(self.after_blob if self.after_blob is not None else self.args_blob)

    def sha256(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.args_blob)
        digest.update(self.ret_blob)
        digest.update(self.after_blob or b"")
        return digest.hexdigest()


def invoke(function: Callable, signature: list, objects: dict) -> Any:
    args: list = []
    kwargs: dict = {}
    for kind, name in signature:
        value = objects[name]
        if kind == "pos":
            args.append(value)
        elif kind == "var":
            args.extend(value)
        elif kind == "kw":
            kwargs[name] = value
        elif kind == "varkw":
            kwargs.update(value)
    return function(*args, **kwargs)


def load_cases(directory: Path) -> list[Case]:
    cases = []
    for path in sorted(Path(directory).glob("*.pkl")):
        with open(path, "rb") as handle:
            raw = pickle.load(handle)
        cases.append(
            Case(
                path=path,
                index=int(raw.get("index", 0)),
                signature=[tuple(item) for item in raw["signature"]],
                args_blob=raw["args"],
                ret_blob=raw["ret"],
                after_blob=raw.get("after"),
                seconds=float(raw.get("seconds", 0.0)),
                nbytes=int(raw.get("nbytes", 0)),
            )
        )
    return cases
