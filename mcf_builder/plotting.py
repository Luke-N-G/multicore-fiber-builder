"""Shared Matplotlib drawing, so every window uses the same visual language.

Colour roles
------------
* Field sign (supermodes): red = positive, blue = negative, grey = ~zero.
  Circle area encodes |amplitude|; a "+ / −" legend explains the colours.
* Power: one blue ramp, light (zero) to dark (maximum).
* Cores that have to be told apart (power curves): fixed categorical order.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager, patheffects
from matplotlib.collections import EllipseCollection, LineCollection, PathCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.path import Path
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

from . import physics

# ── Palette ──────────────────────────────────────────────────────────────────

TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"

CORE = "#257de0"
CORE_EDGE = "#1757ac"
COUPLING = "#8a94a3"
COUPLING_FAINT = "#d5d9df"
SELECTION = "#f47230"
WARNING = "#dc3c3d"

POSITIVE = "#ec4647"
NEGATIVE = "#257de0"
ZERO = "#efefef"

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MUTED_SERIES = "#c9ced6"

BLUE_RAMP = ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
POWER_CMAP = LinearSegmentedColormap.from_list("power", BLUE_RAMP)
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "diverging", ["#0f4a96", "#519ced", ZERO, "#f08080", "#b3261e"]
)

LABEL_HALO = [patheffects.withStroke(linewidth=2.5, foreground="white")]
MAX_LABELLED_CORES = 40


def apply_style() -> None:
    """Global Matplotlib defaults matching the application theme."""
    # frame() deliberately lets Matplotlib widen one axis to keep circles round.
    logging.getLogger("matplotlib.axes._base").addFilter(
        lambda record: "fulfill fixed data aspect" not in record.getMessage()
    )
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Segoe UI", "Inter", "Helvetica", "Arial") if f in available), None)
    if family:
        mpl.rcParams["font.family"] = family
    mpl.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "normal",
            "axes.edgecolor": AXIS,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "legend.frameon": False,
            "figure.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


# ── Small helpers ────────────────────────────────────────────────────────────


def series_color(index: int) -> str:
    """Categorical colour for core `index`; cores beyond 8 share a muted grey."""
    return SERIES[index] if index < len(SERIES) else MUTED_SERIES


def clean_axes(ax) -> None:
    """Remove ticks and frame: for drawings where coordinates carry no meaning."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def nearest_spacing(xy: np.ndarray, default: float = 1.0) -> float:
    """Median nearest-neighbour distance (used to size circles so they never overlap)."""
    if len(xy) < 2:
        return default
    d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    np.fill_diagonal(d, np.inf)
    nearest = d.min(axis=1)
    nearest = nearest[nearest > 0]
    return float(np.median(nearest)) if nearest.size else default


def frame(ax, xy: np.ndarray, pad: float, fill: bool = False) -> None:
    """Show all cores with `pad` (data units) around them, keeping circles round.

    fill=False shrinks the axes box to the data's aspect ratio (nothing is ever
    cut off). fill=True keeps the axes box and widens the limits instead, as
    the editing canvas should use all of its space.
    """
    if len(xy) == 0:
        (x0, y0), (x1, y1) = (-pad, -pad), (pad, pad)
    else:
        (x0, y0), (x1, y1) = xy.min(axis=0) - pad, xy.max(axis=0) + pad
    if fill:
        box = ax.get_position()
        width_in, height_in = ax.figure.get_size_inches()
        box_ratio = (box.height * height_in) / (box.width * width_in)
        if (y1 - y0) / (x1 - x0) < box_ratio:
            grow = ((x1 - x0) * box_ratio - (y1 - y0)) / 2
            y0, y1 = y0 - grow, y1 + grow
        else:
            grow = ((y1 - y0) / box_ratio - (x1 - x0)) / 2
            x0, x1 = x0 - grow, x1 + grow
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal", adjustable="datalim" if fill else "box")


def label_cores(ax, xy: np.ndarray, *, size: float = 8, color: str = TEXT) -> list:
    """Core numbers with a white halo so they read on any fill."""
    if len(xy) > MAX_LABELLED_CORES:
        return []
    return [
        ax.text(
            x,
            y,
            str(i),
            ha="center",
            va="center",
            fontsize=size,
            color=color,
            fontweight="bold",
            path_effects=LABEL_HALO,
            zorder=6,
        )
        for i, (x, y) in enumerate(xy)
    ]


@lru_cache(maxsize=4096)
def _number_path(text: str, size: float, family: tuple) -> Path:
    """Outline of `text` in bold, centred on the origin, in points."""
    font = font_manager.FontProperties(family=list(family), weight="bold")
    path = TextPath((0, 0), text, size=size, prop=font)
    (x0, y0), (x1, y1) = path.vertices.min(axis=0), path.vertices.max(axis=0)
    return path.transformed(Affine2D().translate(-(x0 + x1) / 2, -(y0 + y1) / 2))


def number_labels(ax, xy: np.ndarray, numbers, *, size: float = 8.5, **style) -> PathCollection:
    """Many short numbers drawn as one collection of glyph outlines, centred on `xy`.

    Much faster to draw than one Text per number (hundreds of cores), and the
    numbers keep their size in points when zooming.
    """
    family = tuple(np.atleast_1d(mpl.rcParams["font.family"]))
    labels = PathCollection(
        [_number_path(str(n), size, family) for n in numbers],
        offsets=xy,
        offset_transform=ax.transData,
        transform=Affine2D().scale(1 / 72) + ax.figure.dpi_scale_trans,  # points
        **style,
    )
    ax.add_collection(labels, autolim=False)
    return labels


def draw_couplings(ax, xy: np.ndarray, pairs, *, color=COUPLING_FAINT, width=1.5) -> LineCollection:
    segments = [(xy[i], xy[j]) for i, j, *_ in pairs]
    lines = LineCollection(segments, colors=color, linewidths=width, zorder=1, capstyle="round")
    ax.add_collection(lines)
    return lines


def circles(ax, xy: np.ndarray, radii, **style) -> EllipseCollection:
    """Circles whose radius is in data units (they scale with zoom)."""
    diameters = 2 * np.broadcast_to(np.asarray(radii, dtype=float), (len(xy),))
    collection = EllipseCollection(
        diameters,
        diameters,
        np.zeros(len(xy)),
        units="xy",
        offsets=xy,
        offset_transform=ax.transData,
        **style,
    )
    ax.add_collection(collection)
    return collection


def set_radii(collection: EllipseCollection, radii) -> None:
    diameters = 2 * np.asarray(radii, dtype=float)
    collection.set_widths(diameters)
    collection.set_heights(diameters)


# ── Field (supermode / excitation) drawings ──────────────────────────────────


@dataclass
class FieldDrawing:
    """Artists of a fibre cross-section whose cores are sized and coloured by a field."""

    cores: EllipseCollection
    couplings: LineCollection
    labels: list
    max_radius: float


def amplitude_radii(max_radius: float, amplitude: np.ndarray) -> np.ndarray:
    """Circle area proportional to amplitude, with a small floor so zero stays visible."""
    return max_radius * np.sqrt(0.06 + 0.94 * np.clip(amplitude, 0, 1))


def sign_colors(field: np.ndarray, tol: float = 1e-3) -> list[str]:
    scaled = field / max(np.abs(field).max(), 1e-300)
    return [POSITIVE if v > tol else NEGATIVE if v < -tol else ZERO for v in scaled]


def draw_field(ax, xy: np.ndarray, pairs, field: np.ndarray, *, labels=True) -> FieldDrawing:
    """Real field: circle area = |amplitude|, colour = sign. Returns updatable artists."""
    max_radius = 0.45 * nearest_spacing(xy)
    couplings = draw_couplings(ax, xy, pairs)
    cores = circles(ax, xy, max_radius, edgecolors=TEXT_SECONDARY, linewidths=0.6, zorder=3)
    drawing = FieldDrawing(cores, couplings, label_cores(ax, xy) if labels else [], max_radius)
    update_field(drawing, field)
    clean_axes(ax)
    frame(ax, xy, pad=1.1 * max_radius)
    return drawing


def update_field(drawing: FieldDrawing, field: np.ndarray) -> None:
    field = np.real(field)
    amplitude = np.abs(field) / max(np.abs(field).max(), 1e-300)
    set_radii(drawing.cores, amplitude_radii(drawing.max_radius, amplitude))
    drawing.cores.set_facecolors(sign_colors(field))


def sign_handles() -> list[Line2D]:
    """Legend entries explaining the red / blue sign colours."""
    return [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            markersize=8,
            markerfacecolor=c,
            markeredgecolor=TEXT_SECONDARY,
            markeredgewidth=0.6,
            label=name,
        )
        for c, name in ((POSITIVE, "+"), (NEGATIVE, "−"))
    ]


def sign_legend(ax, **kwargs) -> None:
    ax.legend(
        handles=sign_handles(),
        title="Field sign",
        ncols=2,
        handletextpad=0.2,
        columnspacing=0.8,
        **kwargs,
    )


# ── Power drawings ───────────────────────────────────────────────────────────


def draw_power(ax, xy: np.ndarray, pairs, power: np.ndarray, *, outline=None) -> FieldDrawing:
    """Power in [0, 1]: circle area and colour both encode it.

    `outline` optionally gives each core an edge colour (e.g. its series colour).
    """
    max_radius = 0.45 * nearest_spacing(xy)
    couplings = draw_couplings(ax, xy, pairs)
    cores = circles(
        ax,
        xy,
        max_radius,
        cmap=POWER_CMAP,
        norm=mpl.colors.Normalize(0, 1),
        edgecolors=outline if outline is not None else TEXT_SECONDARY,
        linewidths=1.6 if outline is not None else 0.6,
        zorder=3,
    )
    drawing = FieldDrawing(cores, couplings, label_cores(ax, xy), max_radius)
    update_power(drawing, power)
    clean_axes(ax)
    frame(ax, xy, pad=1.1 * max_radius)
    return drawing


def relocate(drawing: FieldDrawing, ax, xy: np.ndarray, pairs) -> None:
    """Move an existing field or power drawing to new core positions and couplings.

    The number of cores must be unchanged; call update_field / update_power after.
    """
    drawing.max_radius = 0.45 * nearest_spacing(xy)
    drawing.cores.set_offsets(xy)
    drawing.couplings.set_segments([(xy[i], xy[j]) for i, j, *_ in pairs])
    for label, position in zip(drawing.labels, xy):
        label.set_position(position)
    frame(ax, xy, pad=1.1 * drawing.max_radius)


def update_power(drawing: FieldDrawing, power: np.ndarray) -> None:
    power = np.clip(power, 0, 1)
    set_radii(drawing.cores, amplitude_radii(drawing.max_radius, power))
    drawing.cores.set_array(power)


# ── Field pictures (geometry mode) ───────────────────────────────────────────


@dataclass
class FieldPicture:
    """A cross-section image built from the cores' LP01 fields."""

    image: object  # AxesImage
    basis: np.ndarray  # (N, ny, nx) normalised core fields on the grid
    signed: bool  # True: real field (red/blue); False: intensity (blue ramp)
    labels: list


def field_grid(design, pixels: int) -> tuple[np.ndarray, np.ndarray]:
    """x and y sample points (µm) covering all cores and their evanescent tails."""
    xy = design.positions()
    reach = max(
        2.5 * physics.core_mode(c, design.geometry).mode_field_radius_um for c in design.cores
    )
    (x0, y0), (x1, y1) = xy.min(axis=0) - reach, xy.max(axis=0) + reach
    step = max(x1 - x0, y1 - y0) / pixels
    return np.arange(x0, x1 + step, step), np.arange(y0, y1 + step, step)


def field_sampling(design, pixels: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(x, y, basis) for draw_field_picture; reuse it while the design is unchanged."""
    x, y = field_grid(design, pixels)
    return x, y, physics.field_basis(design, x, y)


def draw_field_picture(ax, design, values, *, signed: bool, sampling=None, labels=True):
    """Image of the fibre's transverse field.

    signed=True: `values` are real core amplitudes (a supermode); shows the field
    with its sign. signed=False: `values` are complex amplitudes (N,) or a
    coherence matrix (N, N); shows the intensity. `sampling` comes from
    field_sampling() (computed here at 220 pixels if omitted).
    """
    x, y, basis = sampling if sampling is not None else field_sampling(design, 220)
    image = ax.imshow(
        np.zeros((len(y), len(x))),
        extent=(x[0], x[-1], y[0], y[-1]),
        origin="lower",
        cmap=DIVERGING_CMAP if signed else POWER_CMAP,
        vmin=-1 if signed else 0,
        vmax=1,
        interpolation="bilinear",
    )
    xy = design.positions()
    circles(
        ax,
        xy,
        [c.radius_um for c in design.cores],
        facecolors="none",
        edgecolors=TEXT_SECONDARY,
        linewidths=0.6,
        alpha=0.6,
        zorder=3,
    )
    picture = FieldPicture(image, basis, signed, label_cores(ax, xy, size=7) if labels else [])
    update_field_picture(picture, values)
    clean_axes(ax)
    ax.set_aspect("equal", adjustable="box")
    return picture


def update_field_picture(picture: FieldPicture, values) -> None:
    values = np.asarray(values)
    if picture.signed:
        field = np.tensordot(np.real(values), picture.basis, axes=1)
        data = field / max(np.abs(field).max(), 1e-300)
    else:
        if values.ndim == 1:  # coherent field: |Σ a_i ψ_i|²
            intensity = np.abs(np.tensordot(values, picture.basis, axes=1)) ** 2
        else:  # coherence matrix R_ij = <a_i a_j*>: Σ_ij R_ij ψ_i ψ_j
            intensity = np.einsum(
                "ij,ixy,jxy->xy", np.real(values), picture.basis, picture.basis, optimize=True
            )
        data = intensity / max(intensity.max(), 1e-300)
    picture.image.set_data(data)
