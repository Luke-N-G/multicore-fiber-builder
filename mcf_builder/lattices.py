"""Generators for regular core arrangements.

Every generator returns a `Lattice`: core positions plus the nearest-neighbour
pairs, which become the couplings in topology mode.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Pair

LATTICE_TYPES = ("hexagonal", "square", "ring", "line")


@dataclass(frozen=True)
class Lattice:
    positions: np.ndarray  # (N, 2)
    edges: list[Pair]

    @property
    def n_cores(self) -> int:
        return len(self.positions)


def neighbour_edges(positions: np.ndarray, pitch: float, rtol: float = 1e-6) -> list[Pair]:
    """All pairs of cores whose distance equals the pitch."""
    n = len(positions)
    edges = []
    for i in range(n):
        d = np.hypot(*(positions[i + 1 :] - positions[i]).T)
        for offset in np.flatnonzero(np.isclose(d, pitch, rtol=rtol)):
            edges.append((i, i + 1 + int(offset)))
    return edges


def line(n: int, pitch: float) -> Lattice:
    n = max(2, n)
    x = (np.arange(n) - (n - 1) / 2) * pitch
    positions = np.column_stack([x, np.zeros(n)])
    return Lattice(positions, [(i, i + 1) for i in range(n - 1)])


def ring(n: int, pitch: float) -> Lattice:
    """n cores on a circle, neighbours `pitch` apart."""
    n = max(3, n)
    radius = pitch / (2 * np.sin(np.pi / n))
    theta = 2 * np.pi * np.arange(n) / n
    positions = radius * np.column_stack([np.cos(theta), np.sin(theta)])
    edges = [(i, i + 1) for i in range(n - 1)] + [(0, n - 1)]
    return Lattice(positions, edges)


def square(rows: int, cols: int, pitch: float) -> Lattice:
    """Row-major grid, numbered from the top-left corner."""
    rows, cols = max(1, rows), max(1, cols)
    r, c = np.divmod(np.arange(rows * cols), cols)
    positions = np.column_stack([(c - (cols - 1) / 2) * pitch, ((rows - 1) / 2 - r) * pitch])
    return Lattice(positions, neighbour_edges(positions, pitch))


def hexagonal(rings: int, pitch: float) -> Lattice:
    """Centre core plus `rings` hexagonal rings (1, 7, 19, 37, ... cores).

    Cores are numbered from the centre outwards, counter-clockwise within a ring.
    """
    rings = max(0, rings)
    points = []
    for q in range(-rings, rings + 1):
        for r in range(max(-rings, -q - rings), min(rings, -q + rings) + 1):
            ring_index = (abs(q) + abs(r) + abs(q + r)) // 2
            x, y = q + r / 2, r * np.sqrt(3) / 2
            angle = np.arctan2(y, x) % (2 * np.pi)
            points.append((ring_index, round(angle, 9), x * pitch, y * pitch))
    points.sort()
    positions = np.array([(x, y) for *_, x, y in points])
    return Lattice(positions, neighbour_edges(positions, pitch))


def make(kind: str, pitch: float, *, n: int = 6, rows: int = 3, cols: int = 3, rings: int = 1):
    """Build a lattice by name; extra arguments are used only where they apply."""
    if kind == "hexagonal":
        return hexagonal(rings, pitch)
    if kind == "square":
        return square(rows, cols, pitch)
    if kind == "ring":
        return ring(n, pitch)
    if kind == "line":
        return line(n, pitch)
    raise ValueError(f"Unknown lattice type: {kind!r}")
