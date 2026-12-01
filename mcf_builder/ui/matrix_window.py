"""Coupling matrix viewer: heatmap, full-precision table, copy and CSV export."""

from __future__ import annotations

from tkinter import filedialog, ttk

import numpy as np

from .. import plotting
from .analysis import AnalysisWindow
from .widgets import FigurePanel

MAX_TICK_LABELS = 30


class MatrixWindow(AnalysisWindow):
    def __init__(self, app):
        super().__init__(app, "Coupling matrix", "820x640")
        top = ttk.Frame(self, padding=(12, 10))
        top.pack(fill="x")
        self.info = ttk.Label(top)
        self.info.pack(side="left")
        ttk.Button(top, text="Export CSV…", command=self.export_csv).pack(side="right")
        ttk.Button(top, text="Copy", command=self.copy).pack(side="right", padx=6)

        tabs = ttk.Notebook(self)
        tabs.pack(fill="both", expand=True, padx=12)
        self.heatmap = FigurePanel(tabs, figsize=(6, 5), layout="constrained")
        tabs.add(self.heatmap, text="Heatmap")
        table_frame = ttk.Frame(tabs)
        tabs.add(table_frame, text="Table")
        self.table = ttk.Treeview(table_frame, show="headings")
        ys = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        xs = ttk.Scrollbar(table_frame, orient="horizontal", command=self.table.xview)
        self.table.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.table.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)

        bottom = ttk.Frame(self, padding=(12, 6))
        bottom.pack(fill="x", side="bottom", before=tabs)
        self.hover = ttk.Label(bottom, text="Hover over a cell to read its value")
        self.hover.pack(side="left")
        self.live_note(bottom).pack(side="right")

        self.heatmap.canvas.mpl_connect("motion_notify_event", self._on_hover)
        self.refresh()

    @property
    def unit(self) -> str:
        return " 1/m" if self.physical_units else ""

    def refresh(self) -> None:
        self.C = self.app.matrix().copy()
        n = len(self.C)
        note = (
            "diagonal: β − mean β, off-diagonal: κ, in 1/m"
            if self.physical_units
            else "symmetric, zero diagonal"
        )
        self.info.configure(text=f"{n} × {n} coupling matrix  ·  {note}")
        self._draw_heatmap()
        self._fill_table()

    def _draw_heatmap(self) -> None:
        fig = self.heatmap.figure
        fig.clear()
        ax = fig.add_subplot()
        limit = max(np.abs(self.C).max(), 1e-300)
        image = ax.imshow(
            self.C, cmap=plotting.DIVERGING_CMAP, vmin=-limit, vmax=limit, interpolation="nearest"
        )
        n = len(self.C)
        ticks = np.arange(n) if n <= MAX_TICK_LABELS else np.linspace(0, n - 1, 10, dtype=int)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel("Core")
        ax.set_ylabel("Core")
        ax.xaxis.set_ticks_position("top")
        ax.xaxis.set_label_position("top")
        for spine in ax.spines.values():
            spine.set_visible(False)
        bar = fig.colorbar(image, ax=ax, shrink=0.85)
        bar.set_label("κ (1/m)" if self.physical_units else "Coupling")
        bar.outline.set_visible(False)
        self.ax = ax
        self.heatmap.draw()

    def _fill_table(self) -> None:
        n = len(self.C)
        columns = ["core"] + [str(j) for j in range(n)]
        self.table.configure(columns=columns)
        self.table.heading("core", text="")
        self.table.column("core", width=44, anchor="center", stretch=False)
        for j in range(n):
            self.table.heading(str(j), text=str(j))
            self.table.column(str(j), width=78, anchor="e", stretch=False)
        self.table.delete(*self.table.get_children())
        for i, row in enumerate(self.C):
            self.table.insert("", "end", values=[i] + [f"{v:.5g}" for v in row])

    def _on_hover(self, event) -> None:
        if event.inaxes is not getattr(self, "ax", None):
            return
        i, j = int(round(event.ydata)), int(round(event.xdata))
        if 0 <= i < len(self.C) and 0 <= j < len(self.C):
            self.hover.configure(text=f"C[{i}, {j}] = {self.C[i, j]:.6g}{self.unit}")

    def copy(self) -> None:
        text = "\n".join("\t".join(repr(float(v)) for v in row) for row in self.C)
        self.clipboard_clear()
        self.clipboard_append(text)
        self.hover.configure(text="Matrix copied as tab-separated text")

    def export_csv(self) -> None:
        name = filedialog.asksaveasfilename(
            parent=self, defaultextension=".csv", filetypes=[("CSV", "*.csv")]
        )
        if name:
            np.savetxt(name, self.C, delimiter=",", fmt="%.10g")
