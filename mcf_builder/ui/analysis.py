"""Base class for analysis windows that follow the design live."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, ttk

IMAGE_TYPES = [("PNG image", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")]


class AnalysisWindow(tk.Toplevel):
    """A window that recomputes itself whenever the design changes.

    Subclasses build their widgets in `__init__` and implement `refresh()`.
    """

    def __init__(self, app, title: str, size: str):
        super().__init__(app.root)
        self.app = app
        self.title(title)
        self.geometry(size)
        self.minsize(640, 420)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Escape>", lambda e: self.close())
        self._stale = False  # the design changed while the window was minimised
        self.bind("<Map>", self._on_map, add="+")
        app.subscribe(self._design_changed)

    @property
    def design(self):
        return self.app.design

    @property
    def physical_units(self) -> bool:
        """True in geometry mode, where κ is in 1/m and z in metres."""
        return self.design.is_geometry

    def _design_changed(self) -> None:
        if not self.winfo_exists():
            return
        if self.design.n_cores == 0:
            self.close()
            return
        if self.state() in ("iconic", "withdrawn"):
            self._stale = True  # refreshed when shown again
            return
        self.refresh()

    def _on_map(self, event) -> None:
        if event.widget is self and self._stale:
            self._stale = False
            self.refresh()

    def refresh(self) -> None:
        raise NotImplementedError

    # ── Settings saved with the design ───────────────────────────────────────

    settings_key: str = ""  # entry of FiberDesign.analysis owned by this window

    def saved_settings(self) -> dict:
        """This window's settings from the design file (empty if none were saved)."""
        return dict(self.design.analysis.get(self.settings_key, {}))

    def save_settings(self, settings: dict) -> None:
        """Store settings in the design, so File → Save keeps them. Not an undo step."""
        if self.design.analysis.get(self.settings_key) != settings:
            self.design.analysis[self.settings_key] = settings
            self.app.analysis_changed()

    def close(self) -> None:
        self.app.unsubscribe(self._design_changed)
        self.destroy()

    def live_note(self, parent) -> ttk.Label:
        return ttk.Label(
            parent, text="Updates automatically as you edit the design", style="Muted.TLabel"
        )

    def save_figure(self, figure) -> None:
        name = filedialog.asksaveasfilename(
            parent=self, defaultextension=".png", filetypes=IMAGE_TYPES
        )
        if name:
            figure.savefig(name)
