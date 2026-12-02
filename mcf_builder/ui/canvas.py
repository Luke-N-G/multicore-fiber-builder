"""The interactive design canvas.

Drawing is split into layers that can be rebuilt independently:
  couplings – lines (and optional value labels) between cores
  cores     – core markers / circles and their numbers
  overlay   – selection, hover, the selection box and the coupling tool's rubber band
  moving    – the core being dragged, drawn on top of a cached background

The overlay and moving layers are "animated": a full draw leaves them out and
caches the result, then they are painted on top of that cache ("blitting").
Hovering and selecting therefore never redraw the whole design.
"""

from __future__ import annotations

from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import AutoLocator, MultipleLocator, NullLocator

from .. import physics, plotting
from .selection import Selection
from .widgets import keep_figure_fitted

CORE_SIZE_PT = 22  # diameter of a core marker in topology mode [points]
HIT_PX = 6  # extra click tolerance around cores and couplings [pixels]
DRAG_THRESHOLD_PX = 3  # movement needed before a click becomes a drag
MAX_VALUE_LABELS = 80  # coupling values are hidden above this many couplings
MAX_CORE_LABELS = 200  # core numbers are hidden above this many cores
ZOOM_STEP = 1.2

HOVER = "#9dc8f7"


class DesignCanvas(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.figure = Figure(figsize=(7, 7))
        self.ax = self.figure.add_axes([0, 0, 1, 1])
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.widget = self.canvas.get_tk_widget()
        self.widget.configure(highlightthickness=0, takefocus=True)
        self.widget.pack(fill="both", expand=True)
        self._fitted_once = False
        keep_figure_fitted(self.canvas, on_fitted=self._first_fit)

        self.layers: dict[str, list] = {"couplings": [], "cores": [], "overlay": [], "moving": []}
        self._mode_drawn = None
        self._background = None  # canvas snapshot used while dragging
        self._overlay_background = None  # canvas without the overlay, after a full draw

        self._drag = None  # dict while cores are being dragged
        self._box = None  # dict while a selection box is being drawn
        self._space_down = False
        self._pan = None  # dict while the view is being panned
        self.pending_core: int | None = None  # first core picked by the coupling tool
        self._hover: Selection | None = None
        self._last_hit: Selection | None = None  # for double-click detection
        self._cursor = None  # last cursor position in data coordinates

        for name, handler in (
            ("button_press_event", self._on_press),
            ("button_release_event", self._on_release),
            ("motion_notify_event", self._on_motion),
            ("scroll_event", self._on_scroll),
            ("figure_leave_event", self._on_leave),
            ("draw_event", self._on_full_draw),
        ):
            self.canvas.mpl_connect(name, handler)
        self.widget.bind("<KeyPress-space>", lambda e: self._set_space(True))
        self.widget.bind("<KeyRelease-space>", lambda e: self._set_space(False))

    # ── Public API ───────────────────────────────────────────────────────────

    @property
    def design(self):
        return self.app.design

    def redraw(self) -> None:
        """Rebuild every layer (after anything other than a drag changed)."""
        if self._mode_drawn != self.design.mode:
            self._style_axes()
        self._draw_couplings()
        self._draw_cores()
        self._draw_overlay()
        self.request_draw()

    def request_draw(self) -> None:
        """Full redraw at the next idle moment (the overlay is painted after it)."""
        self._overlay_background = None
        self.canvas.draw_idle()

    def show_overlay(self) -> None:
        """Rebuild the overlay (selection, hover…) and paint it without a full redraw."""
        self._draw_overlay()
        self._paint_overlay()

    def _on_full_draw(self, _event) -> None:
        if self._drag is not None:
            return  # the drag keeps its own background
        self._overlay_background = self.canvas.copy_from_bbox(self.figure.bbox)
        self._paint_overlay()

    def _paint_overlay(self) -> None:
        if self._overlay_background is None:
            self.canvas.draw_idle()  # paints the overlay when it is done
            return
        self.canvas.restore_region(self._overlay_background)
        for artist in self.layers["overlay"]:
            self.ax.draw_artist(artist)
        self.canvas.blit(self.figure.bbox)

    def fit_view(self) -> None:
        xy = self.design.positions()
        if self.design.is_geometry:
            radius = max((c.radius_um for c in self.design.cores), default=5.0)
            pad = 3 * radius + 0.3 * self.design.pitch
        else:
            pad = 0.7 * self.design.pitch
        if len(xy) == 0:
            pad = 2 * self.design.pitch
        plotting.frame(self.ax, xy, pad, fill=True)
        self.redraw()

    def _first_fit(self) -> None:
        """Fit the view once the window has its real size (see keep_figure_fitted)."""
        if not self._fitted_once:
            self._fitted_once = True
            self.fit_view()

    def cancel_pending(self) -> None:
        if self.pending_core is not None:
            self.pending_core = None
            self.show_overlay()

    def export(self, path: str) -> None:
        """Save the design as a picture (without selection or hover highlights)."""
        self.figure.savefig(path)

    # ── Axes styling ─────────────────────────────────────────────────────────

    def _style_axes(self) -> None:
        geometry = self.design.is_geometry
        ax = self.ax
        ax.set_position([0.075, 0.065, 0.905, 0.915] if geometry else [0.005, 0.005, 0.99, 0.99])
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("x (µm)" if geometry else "")
        ax.set_ylabel("y (µm)" if geometry else "")
        for spine in ax.spines.values():
            spine.set_visible(geometry)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        self._mode_drawn = self.design.mode
        self.update_grid()

    def update_grid(self) -> None:
        """Ticks in µm for geometry mode; a light grid when snapping is on."""
        ax = self.ax
        snap = self.app.view.snap.get()
        step = self.snap_step()
        for axis in (ax.xaxis, ax.yaxis):
            if snap:
                axis.set_major_locator(MultipleLocator(step))
            elif self.design.is_geometry:
                axis.set_major_locator(AutoLocator())
            else:
                axis.set_major_locator(NullLocator())
        show_labels = self.design.is_geometry and not snap
        ax.tick_params(
            length=0 if not show_labels else 3.5, labelbottom=show_labels, labelleft=show_labels
        )
        ax.grid(snap or self.design.is_geometry)
        self.request_draw()

    def snap_step(self) -> float:
        return self.design.pitch / 2

    # ── Layers ───────────────────────────────────────────────────────────────

    def _clear(self, layer: str) -> None:
        for artist in self.layers[layer]:
            artist.remove()
        self.layers[layer] = []

    def _draw_couplings(self, exclude=frozenset()) -> None:
        """Coupling lines and values, leaving out those touching the cores in `exclude`."""
        self._clear("couplings")
        pairs = self.app.display_pairs()
        label_mode = self._value_label_mode(pairs)
        shown = [p for p in pairs if p[0] not in exclude and p[1] not in exclude]
        self.layers["couplings"] = self._coupling_artists(shown, label_mode == "each")
        if label_mode == "note":
            unit = " 1/m" if self.design.is_geometry else ""
            note = self.ax.text(
                0.01,
                0.01,
                f"All couplings: κ = {pairs[0][2]:.3g}{unit}",
                transform=self.ax.transAxes,
                fontsize=9,
                color=plotting.TEXT_SECONDARY,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9),
                zorder=6,
            )
            self.layers["couplings"].append(note)

    def _value_label_mode(self, pairs) -> str | None:
        """'each' to label every coupling, 'note' for one note when all are equal."""
        if not pairs or not self.app.view.show_values.get():
            return None
        values = np.array([k for *_, k in pairs])
        if np.allclose(values, values[0], rtol=1e-9, atol=0):
            return "note"
        return "each" if len(pairs) <= MAX_VALUE_LABELS else None

    def _coupling_artists(self, pairs, labels: bool) -> list:
        if not pairs:
            return []
        xy = self.design.positions()
        values = np.array([k for *_, k in pairs])
        scale = max((abs(k) for *_, k in self.app.display_pairs()), default=1.0)
        strength = np.abs(values) / max(scale, 1e-300)
        lines = LineCollection(
            [(xy[i], xy[j]) for i, j, _ in pairs],
            linewidths=1.2 + 2.8 * strength,
            colors=plotting.COUPLING,
            linestyles=["solid" if k >= 0 else (0, (4, 3)) for k in values],
            alpha=0.45 + 0.55 * strength if self.design.is_geometry else 0.9,
            capstyle="round",
            zorder=1,
        )
        self.ax.add_collection(lines)
        artists = [lines]
        if labels:
            for (i, j, k), s in zip(pairs, strength):
                x, y = (xy[i] + xy[j]) / 2
                faint = self.design.is_geometry and s < 0.5
                text = self.ax.text(
                    x,
                    y,
                    f"{k:.3g}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=plotting.TEXT_SECONDARY if faint else plotting.TEXT,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
                    zorder=5,
                )
                artists.append(text)
        return artists

    def _draw_cores(self, exclude=frozenset()) -> None:
        """Core markers and numbers, leaving out the cores in `exclude`."""
        self._clear("cores")
        if self.design.n_cores == 0:
            hint = self.ax.text(
                0.5,
                0.5,
                "Click to add cores, or use Generate lattice… (Ctrl+L)",
                transform=self.ax.transAxes,
                ha="center",
                va="center",
                color=plotting.TEXT_SECONDARY,
                fontsize=11,
            )
            self.layers["cores"].append(hint)
            return
        indices = [i for i in range(self.design.n_cores) if i not in exclude]
        self.layers["cores"] = self._core_artists(indices)

    def _core_artists(self, indices: list[int]) -> list:
        """Markers (topology) or true-size circles with mode-field halos (geometry)."""
        if not indices:
            return []
        xy = self.design.positions()[indices]
        if self.design.is_geometry:
            artists = self._geometry_cores(indices, xy)
        else:
            artists = [
                self.ax.scatter(
                    xy[:, 0],
                    xy[:, 1],
                    s=CORE_SIZE_PT**2,
                    c=plotting.CORE,
                    edgecolors="white",
                    linewidths=1.5,
                    zorder=3,
                )
            ]
        if self.app.view.show_labels.get() and self.design.n_cores <= MAX_CORE_LABELS:
            labels = plotting.number_labels(
                self.ax, xy, indices, facecolors="white", linewidths=0, zorder=4
            )
            artists.append(labels)
        return artists

    def _geometry_cores(self, indices: list[int], xy: np.ndarray) -> list:
        design = self.design
        cores = [design.cores[i] for i in indices]
        all_n = np.array([c.n_core for c in design.cores])
        if np.ptp(all_n) > 0:  # colour by refractive index when cores differ
            shade = 0.45 + 0.5 * (np.array([c.n_core for c in cores]) - all_n.min()) / np.ptp(all_n)
            fill = plotting.POWER_CMAP(shade)
        else:
            fill = plotting.CORE
        overlapping = {i for pair in physics.overlapping_pairs(design) for i in pair}
        circles = plotting.circles(
            self.ax,
            xy,
            [c.radius_um for c in cores],
            facecolors=fill,
            edgecolors=[
                plotting.WARNING if i in overlapping else plotting.CORE_EDGE for i in indices
            ],
            linewidths=[2.0 if i in overlapping else 1.2 for i in indices],
            zorder=3,
        )
        halos = plotting.circles(
            self.ax,
            xy,
            [physics.core_mode(c, design.geometry).mode_field_radius_um for c in cores],
            facecolors="none",
            edgecolors=plotting.CORE,
            linewidths=0.8,
            linestyles=(0, (3, 3)),
            alpha=0.5,
            zorder=2,
        )
        return [circles, halos]

    def _draw_overlay(self) -> None:
        """Hover first, then selection on top, then the coupling tool's rubber band."""
        self._clear("overlay")
        selected = self.app.selection
        pending = Selection.core(self.pending_core) if self.pending_core is not None else None
        artists = []
        if self._hover is not None and self._hover not in (selected, pending):
            artists += self._highlight(self._hover, HOVER, 2.0)
        for item in (selected, pending):
            if item is not None:
                artists += self._highlight(item, plotting.SELECTION, 2.4)
        if pending is not None and self._cursor is not None:
            x0, y0 = self.design.positions()[self.pending_core]
            artists += self.ax.plot(
                [x0, self._cursor[0]],
                [y0, self._cursor[1]],
                color=plotting.SELECTION,
                lw=1.5,
                ls=(0, (4, 3)),
                zorder=2,
            )
        if self._box is not None and self._box["rect"] is not None:
            artists.append(self._box["rect"])
        for artist in artists:
            artist.set_animated(True)
        self.layers["overlay"] = artists

    def _highlight(self, selection: Selection, color: str, width: float) -> list:
        """Rings around the selected core(s), or a glow along the selected coupling."""
        xy = self.design.positions()
        if selection.is_coupling:
            i, j = selection.key
            if max(i, j) >= len(xy):
                return []
            return self.ax.plot(
                *xy[[i, j]].T, color=color, lw=6, alpha=0.6, solid_capstyle="round", zorder=0.9
            )
        indices = [i for i in selection.core_indices if i < len(xy)]
        if not indices:
            return []
        if self.design.is_geometry:
            radii = [self.design.cores[i].radius_um * 1.25 for i in indices]
            ring = plotting.circles(
                self.ax,
                xy[indices],
                radii,
                facecolors="none",
                edgecolors=color,
                linewidths=width,
                zorder=3.5,
            )
        else:
            ring = self.ax.scatter(
                *xy[indices].T,
                s=(CORE_SIZE_PT + 9) ** 2,
                facecolors="none",
                edgecolors=color,
                linewidths=width,
                zorder=3.5,
            )
        return [ring]

    # ── Dragging ─────────────────────────────────────────────────────────────
    # The canvas is drawn once without the dragged cores ("background"); while
    # the mouse moves only those cores, their couplings and rings are redrawn
    # on top ("blitting"), so dragging stays smooth with hundreds of cores.

    def _start_drag(self, indices: tuple[int, ...]) -> None:
        moving = frozenset(indices)
        self._draw_couplings(exclude=moving)
        self._draw_cores(exclude=moving)
        self._clear("overlay")
        self._hover = None
        self._overlay_background = None
        self.canvas.draw()
        self._background = self.canvas.copy_from_bbox(self.ax.bbox)

    def update_positions(self) -> None:
        """Redraw the dragged cores at their new positions (called on every mouse move)."""
        if self._drag is None or self._background is None:
            self.redraw()
            return
        indices = self._drag["indices"]
        moving = set(indices)
        self._clear("moving")
        all_pairs = self.app.display_pairs()
        pairs = [p for p in all_pairs if p[0] in moving or p[1] in moving]
        each = self._value_label_mode(all_pairs) == "each"
        artists = self._coupling_artists(pairs, each) + self._core_artists(list(indices))
        if self.app.selection is not None:
            artists += self._highlight(self.app.selection, plotting.SELECTION, 2.4)
        self.layers["moving"] = artists
        self.canvas.restore_region(self._background)
        for artist in artists:
            artist.set_animated(True)
            self.ax.draw_artist(artist)
        self.canvas.blit(self.ax.bbox)

    def _end_drag(self) -> None:
        self._clear("moving")
        self._background = None

    # ── Hit testing ──────────────────────────────────────────────────────────

    def hit(self, event) -> Selection | None:
        """The core or coupling under the mouse, if any."""
        xy = self.design.positions()
        if len(xy) == 0:
            return None
        px = self.ax.transData.transform(xy)
        d = np.hypot(px[:, 0] - event.x, px[:, 1] - event.y)
        if self.design.is_geometry:
            scale = self.ax.transData.transform((1, 0))[0] - self.ax.transData.transform((0, 0))[0]
            radius = np.array([c.radius_um for c in self.design.cores]) * scale
        else:
            radius = np.full(len(xy), CORE_SIZE_PT / 2 * self.figure.dpi / 72)
        inside = d <= np.maximum(radius, 4) + HIT_PX
        if inside.any():
            return Selection.core(int(np.argmin(np.where(inside, d, np.inf))))

        pairs = self.app.display_pairs()
        if not pairs:
            return None
        ij = np.array([(i, j) for i, j, _ in pairs])
        a, b = px[ij[:, 0]], px[ij[:, 1]]
        ab = b - a
        p = np.array([event.x, event.y])
        t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
        dist = np.hypot(*(a + t[:, None] * ab - p).T)
        best = int(np.argmin(dist))
        if dist[best] <= HIT_PX:
            return Selection.coupling(*ij[best])
        return None

    # ── Mouse handling ───────────────────────────────────────────────────────

    def _snapped(self, x: float, y: float) -> tuple[float, float]:
        if self.app.view.snap.get():
            step = self.snap_step()
            return round(x / step) * step, round(y / step) * step
        return x, y

    def _on_press(self, event) -> None:
        if event.inaxes is not self.ax:
            return
        self.widget.focus_set()
        if event.button == 2 or (event.button == 1 and self._space_down):
            self._start_pan(event)
            return
        hit = self.hit(event)
        if event.button == 3:
            self.app.show_context_menu(event.guiEvent, hit)
            return
        if event.button != 1:
            return

        tool = self.app.tool.get()
        # Tk reports two quick clicks as a double-click even when they are far
        # apart, so only treat it as one when both clicks hit the same item.
        if event.dblclick and hit is not None and hit == self._last_hit:
            self.app.select(hit)
            self.app.focus_properties()
            return
        self._last_hit = hit
        if tool == "delete":
            if hit is not None:
                self.app.delete(hit)
            return
        if tool == "coupling":
            self._coupling_click(hit)
            return
        if hit is not None and hit.is_core:
            self._press_core(event, hit.key)
        elif hit is not None:
            self.app.select(hit)
        elif tool == "core":
            self.app.add_core(*self._snapped(event.xdata, event.ydata))
        else:
            self._start_box(event)

    def _press_core(self, event, index: int) -> None:
        """Shift-click toggles a core in the selection; otherwise prepare to drag."""
        selection = self.app.selection
        if shift_held(event):
            self.app.select(selection.toggled(index) if selection else Selection.core(index))
            return
        if selection is None or index not in selection.core_indices:
            self.app.select(Selection.core(index))
        indices = self.app.selection.core_indices  # drag the whole group if one is selected
        core = self.design.cores[index]
        self._drag = {
            "index": index,
            "indices": indices,
            "start": {i: (self.design.cores[i].x, self.design.cores[i].y) for i in indices},
            "moved": False,
            "x": event.x,
            "y": event.y,
            "offset": (core.x - event.xdata, core.y - event.ydata),
        }

    def _drag_to(self, event) -> None:
        drag = self._drag
        if not drag["moved"]:
            if np.hypot(event.x - drag["x"], event.y - drag["y"]) < DRAG_THRESHOLD_PX:
                return
            self.app.record()
            drag["moved"] = True
            self._start_drag(drag["indices"])
        dx, dy = drag["offset"]
        # The grabbed core follows the mouse (and the grid); the others keep their offsets.
        x, y = self._snapped(event.xdata + dx, event.ydata + dy)
        x0, y0 = drag["start"][drag["index"]]
        for i, (xi, yi) in drag["start"].items():
            self.design.move_core(i, xi + x - x0, yi + y - y0)
        self.app.changed(live=True)

    # ── Box selection ────────────────────────────────────────────────────────

    def _start_box(self, event) -> None:
        self._box = {
            "start": (event.xdata, event.ydata),
            "x": event.x,
            "y": event.y,
            "add": shift_held(event),
            "rect": None,
        }

    def _box_to(self, event) -> None:
        box = self._box
        if box["rect"] is None:
            if np.hypot(event.x - box["x"], event.y - box["y"]) < DRAG_THRESHOLD_PX:
                return
            box["rect"] = Rectangle(
                box["start"],
                0,
                0,
                facecolor=plotting.SELECTION,
                alpha=0.08,
                edgecolor=plotting.SELECTION,
                linewidth=1,
                linestyle=(0, (4, 3)),
                zorder=6,
            )
            self.ax.add_patch(box["rect"])
            self._draw_overlay()  # the box is part of the overlay
        (x0, y0), x1, y1 = box["start"], event.xdata, event.ydata
        box["rect"].set_bounds(min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))
        self._paint_overlay()

    def _end_box(self) -> None:
        box, self._box = self._box, None
        if box["rect"] is None:  # a plain click on empty space
            if not box["add"]:
                self.app.select(None)
            return
        x, y, w, h = box["rect"].get_bbox().bounds
        if box["rect"] in self.layers["overlay"]:
            self.layers["overlay"].remove(box["rect"])
        box["rect"].remove()
        xy = self.design.positions()
        inside = np.flatnonzero(
            (xy[:, 0] >= x) & (xy[:, 0] <= x + w) & (xy[:, 1] >= y) & (xy[:, 1] <= y + h)
        )
        current = self.app.selection.core_indices if box["add"] and self.app.selection else ()
        self.app.select(Selection.cores(set(current) | set(inside.tolist())))

    def _coupling_click(self, hit: Selection | None) -> None:
        if hit is None or not hit.is_core:
            self.pending_core = None
            self.app.select(hit)
            return
        if self.pending_core is None or self.pending_core == hit.key:
            # First click picks the core (a second click on it cancels).
            self.pending_core = None if self.pending_core == hit.key else hit.key
            self.app.select(hit if self.pending_core is not None else None)
            self.app.set_hint()
            return
        first, self.pending_core = self.pending_core, None
        self.app.add_coupling(first, hit.key)

    def _on_motion(self, event) -> None:
        if self._pan is not None:
            self._pan_to(event)
            return
        if event.inaxes is not self.ax:
            return
        self._cursor = (event.xdata, event.ydata)
        self.app.show_position(event.xdata, event.ydata)
        if self._drag is not None:
            self._drag_to(event)
            return
        if self._box is not None:
            self._box_to(event)
            return

        hover = self.hit(event)
        if hover != self._hover or self.pending_core is not None:
            self._hover = hover
            self.widget.configure(cursor="hand2" if hover else self._tool_cursor())
            self.show_overlay()

    def _on_release(self, event) -> None:
        if self._pan is not None:
            self._pan = None
            self.widget.configure(cursor=self._tool_cursor())
            self.update_grid()
        if self._box is not None:
            self._end_box()
        if self._drag is not None:
            moved = self._drag["moved"]
            self._drag = None
            if moved:
                self._end_drag()
                self.app.changed()

    def _on_leave(self, _event) -> None:
        self._cursor = None
        if self._hover is not None:
            self._hover = None
            self.show_overlay()
        self.app.show_position(None, None)

    def _on_scroll(self, event) -> None:
        if event.inaxes is not self.ax:
            return
        factor = 1 / ZOOM_STEP if event.button == "up" else ZOOM_STEP
        x, y = event.xdata, event.ydata
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        self.ax.set_xlim(x + (x0 - x) * factor, x + (x1 - x) * factor)
        self.ax.set_ylim(y + (y0 - y) * factor, y + (y1 - y) * factor)
        self.update_grid()

    def _start_pan(self, event) -> None:
        self._pan = {
            "x": event.x,
            "y": event.y,
            "xlim": self.ax.get_xlim(),
            "ylim": self.ax.get_ylim(),
        }
        self.widget.configure(cursor="fleur")

    def _set_space(self, down: bool) -> None:
        """Space held down turns left-drag into panning (like many drawing programs)."""
        self._space_down = down
        if self._pan is None:
            self.widget.configure(cursor="fleur" if down else self._tool_cursor())

    def _pan_to(self, event) -> None:
        pan = self._pan
        (x0, x1), (y0, y1) = pan["xlim"], pan["ylim"]
        bbox = self.ax.bbox
        dx = (event.x - pan["x"]) * (x1 - x0) / bbox.width
        dy = (event.y - pan["y"]) * (y1 - y0) / bbox.height
        self.ax.set_xlim(x0 - dx, x1 - dx)
        self.ax.set_ylim(y0 - dy, y1 - dy)
        self.request_draw()

    def _tool_cursor(self) -> str:
        return {"core": "crosshair", "coupling": "tcross", "delete": "X_cursor"}.get(
            self.app.tool.get(), "arrow"
        )

    def refresh_cursor(self) -> None:
        self.widget.configure(cursor=self._tool_cursor())


def shift_held(event) -> bool:
    """True if Shift was held during a Matplotlib mouse event (read from the Tk event)."""
    try:
        return bool(int(event.guiEvent.state) & 0x0001)
    except (AttributeError, TypeError, ValueError):
        return False
