"""What the user has selected on the canvas."""

from __future__ import annotations

from dataclasses import dataclass

from ..model import Pair


@dataclass(frozen=True)
class Selection:
    kind: str  # "core" or "coupling"
    key: int | Pair  # core index, or (i, j) with i < j

    @classmethod
    def core(cls, index: int) -> Selection:
        return cls("core", int(index))

    @classmethod
    def coupling(cls, i: int, j: int) -> Selection:
        return cls("coupling", (min(i, j), max(i, j)))

    @property
    def is_core(self) -> bool:
        return self.kind == "core"

    @property
    def is_coupling(self) -> bool:
        return self.kind == "coupling"
