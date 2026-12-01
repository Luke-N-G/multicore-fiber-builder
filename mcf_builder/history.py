"""Undo/redo as a stack of design snapshots."""

from __future__ import annotations

from collections import deque

from .model import FiberDesign


class History:
    """Keeps copies of earlier designs. Call `record()` *before* every edit."""

    def __init__(self, limit: int = 200):
        self._undo: deque[FiberDesign] = deque(maxlen=limit)
        self._redo: list[FiberDesign] = []

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def record(self, design: FiberDesign) -> None:
        self._undo.append(design.copy())
        self._redo.clear()

    def undo(self, current: FiberDesign) -> FiberDesign | None:
        """Return the previous design, or None if there is nothing to undo."""
        if not self._undo:
            return None
        self._redo.append(current.copy())
        return self._undo.pop()

    def redo(self, current: FiberDesign) -> FiberDesign | None:
        if not self._redo:
            return None
        self._undo.append(current.copy())
        return self._redo.pop()

    def reset(self) -> None:
        self._undo.clear()
        self._redo.clear()
