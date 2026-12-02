"""Dialog windows."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from tkinter import ttk

from .. import lattices, plotting
from . import theme
from .widgets import FigurePanel

LATTICE_NAMES = {"hexagonal": "Hexagonal", "square": "Square", "ring": "Ring", "line": "Line"}


class LatticeDialog(tk.Toplevel):
    """Pick a lattice with a live preview. Calls on_create(lattice, kappa, replace)."""

    def __init__(self, parent, design, on_create: Callable[[lattices.Lattice, float, bool], None]):
        super().__init__(parent)
        self.title("Generate lattice")
        self.transient(parent)
        self.resizable(False, False)
        self.on_create = on_create
        self.geometry_mode = design.is_geometry

        self.kind = tk.StringVar(value="Hexagonal")
        self.rings = tk.StringVar(value="1")
        self.n = tk.StringVar(value="6")
        self.rows = tk.StringVar(value="3")
        self.cols = tk.StringVar(value="3")
        self.pitch = tk.StringVar(value=f"{design.pitch:g}")
        self.kappa = tk.StringVar(value=f"{design.default_coupling:g}")
        self.replace = tk.BooleanVar(value=True)

        body = ttk.Frame(self, padding=16)
        body.pack(fill="both", expand=True)
        form = ttk.Frame(body)
        form.grid(row=0, column=0, sticky="nw", padx=(0, 16))
        form.columnconfigure(1, weight=1)

        ttk.Label(form, text="Type").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Combobox(
            form,
            textvariable=self.kind,
            values=list(LATTICE_NAMES.values()),
            state="readonly",
            width=12,
        ).grid(row=0, column=1, sticky="ew", pady=4)

        self.size_rows = {
            "rings": self._spin(form, 1, "Rings", self.rings, 0, 12),
            "n": self._spin(form, 2, "Cores", self.n, 2, 500),
            "rows": self._spin(form, 3, "Rows", self.rows, 1, 40),
            "cols": self._spin(form, 4, "Columns", self.cols, 1, 40),
        }
        unit = "µm" if self.geometry_mode else ""
        ttk.Label(form, text=f"Pitch {unit}".strip()).grid(row=5, column=0, sticky="w", pady=4)
        ttk.Entry(form, textvariable=self.pitch, width=10).grid(row=5, column=1, sticky="ew")
        if not self.geometry_mode:
            ttk.Label(form, text="Coupling κ").grid(row=6, column=0, sticky="w", pady=4)
            ttk.Entry(form, textvariable=self.kappa, width=10).grid(row=6, column=1, sticky="ew")

        placement = ttk.Frame(form)
        placement.grid(row=7, column=0, columnspan=2, sticky="w", pady=(10, 0))
        ttk.Radiobutton(
            placement, text="Replace current design", variable=self.replace, value=True
        ).pack(anchor="w")
        ttk.Radiobutton(
            placement, text="Add next to current design", variable=self.replace, value=False
        ).pack(anchor="w")
        self.summary = ttk.Label(form, style="Muted.TLabel")
        self.summary.grid(row=8, column=0, columnspan=2, sticky="w", pady=(10, 0))

        self.preview = FigurePanel(body, figsize=(2.8, 2.8))
        self.preview.grid(row=0, column=1)
        self.ax = self.preview.figure.add_axes([0.03, 0.03, 0.94, 0.94])

        buttons = ttk.Frame(body)
        buttons.grid(row=1, column=0, columnspan=2, sticky="e", pady=(14, 0))
        ttk.Button(buttons, text="Cancel", command=self.destroy).pack(side="right")
        self.create_button = ttk.Button(
            buttons, text="Create", style=theme.ACCENT, command=self._create
        )
        self.create_button.pack(side="right", padx=(0, 8))

        for var in (self.kind, self.rings, self.n, self.rows, self.cols, self.pitch):
            var.trace_add("write", lambda *_: self._update())
        self.bind("<Return>", lambda e: self._create())
        self.bind("<Escape>", lambda e: self.destroy())
        self._update()
        self.grab_set()
        self.focus_force()

    def _spin(self, parent, row, label, var, low, high):
        text = ttk.Label(parent, text=label)
        spin = ttk.Spinbox(parent, textvariable=var, from_=low, to=high, width=8)
        text.grid(row=row, column=0, sticky="w", pady=4)
        spin.grid(row=row, column=1, sticky="ew", pady=4)
        return text, spin

    def _kind(self) -> str:
        return next(k for k, name in LATTICE_NAMES.items() if name == self.kind.get())

    def _lattice(self) -> lattices.Lattice:
        """Build the lattice from the form; raises ValueError on bad input."""
        pitch = float(self.pitch.get())
        if pitch <= 0:
            raise ValueError("The pitch must be positive.")
        return lattices.make(
            self._kind(),
            pitch,
            n=int(self.n.get()),
            rows=int(self.rows.get()),
            cols=int(self.cols.get()),
            rings=int(self.rings.get()),
        )

    def _update(self) -> None:
        kind = self._kind()
        visible = {
            "hexagonal": ["rings"],
            "square": ["rows", "cols"],
            "ring": ["n"],
            "line": ["n"],
        }[kind]
        for name, widgets in self.size_rows.items():
            for widget in widgets:
                if name in visible:
                    widget.grid()
                else:
                    widget.grid_remove()

        self.ax.clear()
        try:
            lattice = self._lattice()
        except ValueError:
            self.summary.configure(text="Enter whole numbers and a positive pitch.")
            self.create_button.state(["disabled"])
            self.preview.draw()
            return
        self.create_button.state(["!disabled"])
        xy = lattice.positions
        self.summary.configure(text=f"{lattice.n_cores} cores · {len(lattice.edges)} couplings")
        plotting.draw_couplings(self.ax, xy, lattice.edges, color=plotting.COUPLING, width=1)
        size = max(6, 60 / max(1, lattice.n_cores) ** 0.5)
        self.ax.scatter(
            *xy.T, s=size**2, c=plotting.CORE, edgecolors="white", linewidths=0.8, zorder=3
        )
        plotting.clean_axes(self.ax)
        plotting.frame(self.ax, xy, pad=0.6 * float(self.pitch.get()))
        self.preview.draw()

    def _create(self) -> None:
        try:
            lattice = self._lattice()
            kappa = float(self.kappa.get())
        except ValueError:
            return
        self.destroy()
        self.on_create(lattice, kappa, self.replace.get())


SHORTCUTS = """Tools
  V  Select / move        A  Add core
  C  Add coupling         D  Delete
  1–4  The same tools, in order

Selecting and editing
  Drag on empty space   Select the cores inside a box
  Shift+click           Add or remove a core from the selection
  Ctrl+A                Select all cores
  Ctrl+C / V / D        Copy / paste / duplicate cores
  Arrow keys            Nudge the selection (Shift: larger steps)
  Delete                Delete the selection
  Double-click          Edit the core or coupling
  Right-click           Menu with these actions
  Ctrl+T                Core table (exact positions, CSV import/export)

Canvas
  Scroll                       Zoom at the cursor
  Middle-drag or Space+drag    Pan
  F                            Fit view
  Esc                          Cancel / clear the selection

File and edit
  Ctrl+N / O / S      New / open / save
  Ctrl+Shift+S        Save as
  Ctrl+E              Export the canvas as an image
  Ctrl+Z / Ctrl+Y     Undo / redo
  Ctrl+L              Generate lattice

Analysis
  Ctrl+K   Coupling matrix
  Ctrl+M   Supermodes
  Ctrl+R   Sweep (geometry mode)
  Ctrl+P   Propagation (Space plays / pauses)"""
