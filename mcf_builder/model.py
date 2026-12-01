"""Fiber design data model: cores, couplings, settings and JSON save/load.

This module knows nothing about physics or the GUI. A `FiberDesign` is the
single source of truth that the canvas draws and the analysis tools read.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np

FILE_FORMAT_VERSION = 1

# Neighbour spacing used for drawing in topology mode (positions have no unit).
TOPOLOGY_PITCH = 1.0

Pair = tuple[int, int]


class DesignMode(str, Enum):
    TOPOLOGY = "topology"  # couplings entered by hand, positions only for drawing
    GEOMETRY = "geometry"  # positions in µm, couplings computed from core physics


@dataclass
class Core:
    x: float
    y: float
    radius_um: float = 4.5
    n_core: float = 1.450


@dataclass
class GeometrySettings:
    n_cladding: float = 1.444
    wavelength_um: float = 1.55
    default_radius_um: float = 4.5
    default_n_core: float = 1.450
    default_pitch_um: float = 25.0
    # Couplings weaker than this fraction of the strongest one are not drawn.
    display_threshold: float = 0.02


def pair(i: int, j: int) -> Pair:
    """Canonical (smaller, larger) key for the coupling between cores i and j."""
    return (i, j) if i < j else (j, i)


@dataclass
class FiberDesign:
    mode: DesignMode = DesignMode.TOPOLOGY
    cores: list[Core] = field(default_factory=list)
    couplings: dict[Pair, float] = field(default_factory=dict)  # topology mode only
    geometry: GeometrySettings = field(default_factory=GeometrySettings)
    default_coupling: float = 1.0  # value given to new couplings in topology mode

    # ── Queries ──────────────────────────────────────────────────────────────

    @property
    def n_cores(self) -> int:
        return len(self.cores)

    @property
    def is_geometry(self) -> bool:
        return self.mode == DesignMode.GEOMETRY

    @property
    def pitch(self) -> float:
        """Typical neighbour spacing for the current mode (µm or arbitrary units)."""
        return self.geometry.default_pitch_um if self.is_geometry else TOPOLOGY_PITCH

    def positions(self) -> np.ndarray:
        """Core centres as an (N, 2) array."""
        return np.array([(c.x, c.y) for c in self.cores], dtype=float).reshape(-1, 2)

    def nearest_neighbour_distance(self) -> float | None:
        """Median distance from each core to its closest neighbour."""
        if self.n_cores < 2:
            return None
        xy = self.positions()
        d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
        np.fill_diagonal(d, np.inf)
        nearest = d.min(axis=1)
        nearest = nearest[nearest > 0]
        return float(np.median(nearest)) if nearest.size else None

    # ── Edits ────────────────────────────────────────────────────────────────

    def add_core(self, x: float, y: float) -> int:
        """Add a core with the default geometry parameters; return its index."""
        g = self.geometry
        self.cores.append(Core(x, y, g.default_radius_um, g.default_n_core))
        return self.n_cores - 1

    def move_core(self, index: int, x: float, y: float) -> None:
        self.cores[index].x = x
        self.cores[index].y = y

    def remove_core(self, index: int) -> None:
        """Delete a core, its couplings, and shift the indices of later cores."""
        del self.cores[index]
        shifted = {}
        for (i, j), k in self.couplings.items():
            if index in (i, j):
                continue
            new_i = i - 1 if i > index else i
            new_j = j - 1 if j > index else j
            shifted[(new_i, new_j)] = k
        self.couplings = shifted

    def set_coupling(self, i: int, j: int, value: float) -> None:
        if i == j:
            raise ValueError("A core cannot couple to itself.")
        self.couplings[pair(i, j)] = float(value)

    def remove_coupling(self, i: int, j: int) -> None:
        self.couplings.pop(pair(i, j), None)

    def clear(self) -> None:
        self.cores.clear()
        self.couplings.clear()

    def set_mode(self, mode: DesignMode) -> None:
        """Switch mode, rescaling positions so the neighbour spacing fits the new units."""
        mode = DesignMode(mode)
        if mode == self.mode:
            return
        old_pitch = self.pitch
        current = self.nearest_neighbour_distance() or old_pitch
        self.mode = mode
        scale = self.pitch / current
        for core in self.cores:
            core.x *= scale
            core.y *= scale

    def copy(self) -> FiberDesign:
        return copy.deepcopy(self)

    # ── Save / load ──────────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "format_version": FILE_FORMAT_VERSION,
            "mode": self.mode.value,
            "default_coupling": self.default_coupling,
            "geometry": asdict(self.geometry),
            "cores": [asdict(c) for c in self.cores],
            "couplings": [[i, j, k] for (i, j), k in sorted(self.couplings.items())],
        }

    @classmethod
    def from_dict(cls, data: dict) -> FiberDesign:
        version = data.get("format_version", FILE_FORMAT_VERSION)
        if version > FILE_FORMAT_VERSION:
            raise ValueError(f"File format version {version} is newer than this program supports.")
        design = cls(
            mode=DesignMode(data.get("mode", DesignMode.TOPOLOGY)),
            cores=[Core(**c) for c in data.get("cores", [])],
            geometry=GeometrySettings(**data.get("geometry", {})),
            default_coupling=float(data.get("default_coupling", 1.0)),
        )
        for i, j, k in data.get("couplings", []):
            if not (0 <= i < design.n_cores and 0 <= j < design.n_cores):
                raise ValueError(f"Coupling ({i}, {j}) refers to a missing core.")
            design.set_coupling(int(i), int(j), k)
        return design

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> FiberDesign:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
