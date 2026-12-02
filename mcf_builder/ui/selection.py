"""What the user has selected on the canvas: one core, several cores, or one coupling."""

from __future__ import annotations

from dataclasses import dataclass

from ..model import Pair


@dataclass(frozen=True)
class Selection:
    kind: str  # "core", "cores" or "coupling"
    key: int | tuple[int, ...] | Pair  # core index, sorted core indices, or (i, j) with i < j

    @classmethod
    def core(cls, index: int) -> Selection:
        return cls("core", int(index))

    @classmethod
    def cores(cls, indices) -> Selection | None:
        """One or more cores; None if `indices` is empty."""
        unique = tuple(sorted({int(i) for i in indices}))
        if not unique:
            return None
        return cls.core(unique[0]) if len(unique) == 1 else cls("cores", unique)

    @classmethod
    def coupling(cls, i: int, j: int) -> Selection:
        return cls("coupling", (min(i, j), max(i, j)))

    @property
    def is_core(self) -> bool:
        return self.kind == "core"

    @property
    def is_group(self) -> bool:
        return self.kind == "cores"

    @property
    def is_coupling(self) -> bool:
        return self.kind == "coupling"

    @property
    def core_indices(self) -> tuple[int, ...]:
        """The selected cores (empty for a coupling)."""
        if self.is_core:
            return (self.key,)
        return self.key if self.is_group else ()

    def toggled(self, index: int) -> Selection | None:
        """This selection with core `index` added or removed (Shift-click)."""
        indices = set(self.core_indices)
        indices ^= {index}
        return Selection.cores(indices)
