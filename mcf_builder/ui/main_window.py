"""Main application window: toolbar, tool palette, canvas, properties panel, status bar.

All edits go through `edit()` (or `record()` + `changed()` for drags), so undo,
redraws and the live analysis windows stay in sync from one place.
"""

from __future__ import annotations

import copy
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np

from .. import __version__, physics
from ..history import History
from ..model import DesignMode, FiberDesign
from . import theme
from .canvas import DesignCanvas
from .dialogs import SHORTCUTS, LatticeDialog
from .panels import PropertiesPanel
from .selection import Selection
from .widgets import Tooltip, is_typing

# Analysis windows are imported when first opened: the editor starts faster.
NOTIFY_DELAY_MS = 150  # analysis windows update once edits pause this long

FILE_TYPES = [("MCF design", "*.json"), ("All files", "*.*")]

TOOLS = [  # (key, label, shortcut, tooltip)
    ("select", "Select", "V", "Select and move cores, select couplings"),
    ("core", "Add core", "A", "Click empty space to add a core"),
    ("coupling", "Add coupling", "C", "Click two cores to connect them"),
    ("delete", "Delete", "D", "Click a core or coupling to delete it"),
]

HINTS = {
    "select": "Click a core or coupling to select it · drag cores to move them · "
    "double-click to edit",
    "core": "Click empty space to add a core · drag cores to move them",
    "coupling": "Click the first core of the new coupling",
    "delete": "Click a core or coupling to delete it",
}


class ViewOptions:
    def __init__(self, root):
        self.show_labels = tk.BooleanVar(root, True)
        self.show_values = tk.BooleanVar(root, True)
        self.snap = tk.BooleanVar(root, False)


class MainWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.design = FiberDesign()
        self.history = History()
        self.selection: Selection | None = None
        self.path: Path | None = None
        self.dirty = False

        self._matrix = None  # cached coupling matrix of the current design
        self._pairs = None  # cached couplings to draw
        self._listeners: list = []  # analysis windows refreshed after each edit
        self._notify_job = None
        self._flash_job = None
        self.windows: dict[str, tk.Toplevel] = {}
        self._clipboard = None  # (cores, couplings between them) from Copy
        self._pastes = 0  # successive pastes are offset further

        self.tool = tk.StringVar(root, "core")
        self.mode = tk.StringVar(root, DesignMode.TOPOLOGY.value)
        self.view = ViewOptions(root)

        root.geometry("1280x820")
        root.minsize(960, 620)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)
        self._build_menu()
        self._build_toolbar()
        self._build_body()
        self._build_statusbar()
        self._bind_keys()
        root.protocol("WM_DELETE_WINDOW", self.quit)

        self.tool.trace_add("write", lambda *_: self._on_tool_change())
        self.root.after_idle(lambda: self._refresh_all(refit=True))

    # ── Layout ───────────────────────────────────────────────────────────────

    def _build_menu(self) -> None:
        menu = tk.Menu(self.root)
        self.root.configure(menu=menu)

        def add(parent, label, command, accel=None):
            parent.add_command(label=label, command=command, accelerator=accel)

        file = tk.Menu(menu)
        add(file, "New", self.new, "Ctrl+N")
        add(file, "Open…", self.open, "Ctrl+O")
        add(file, "Save", self.save, "Ctrl+S")
        add(file, "Save as…", self.save_as, "Ctrl+Shift+S")
        file.add_separator()
        add(file, "Export figure…", self.export_figure, "Ctrl+E")
        file.add_separator()
        add(file, "Quit", self.quit)
        menu.add_cascade(label="File", menu=file)

        edit = tk.Menu(menu)
        add(edit, "Undo", self.undo, "Ctrl+Z")
        add(edit, "Redo", self.redo, "Ctrl+Y")
        edit.add_separator()
        add(edit, "Copy", self.copy, "Ctrl+C")
        add(edit, "Paste", self.paste, "Ctrl+V")
        add(edit, "Duplicate", self.duplicate, "Ctrl+D")
        add(edit, "Select all", self.select_all, "Ctrl+A")
        add(edit, "Delete selection", lambda: self.delete(self.selection), "Del")
        edit.add_separator()
        add(edit, "Core table…", self.show_core_table, "Ctrl+T")
        add(edit, "Generate lattice…", self.open_lattice_dialog, "Ctrl+L")
        add(edit, "Clear all…", self.clear_all)
        menu.add_cascade(label="Edit", menu=edit)
        self.edit_menu = edit

        view = tk.Menu(menu)
        add(view, "Fit view", self.fit_view, "F")
        view.add_separator()
        view.add_checkbutton(
            label="Core numbers", variable=self.view.show_labels, command=self.redraw
        )
        view.add_checkbutton(
            label="Coupling values", variable=self.view.show_values, command=self.redraw
        )
        view.add_checkbutton(
            label="Snap to grid", variable=self.view.snap, command=lambda: self.canvas.update_grid()
        )
        menu.add_cascade(label="View", menu=view)

        analysis = tk.Menu(menu)
        add(analysis, "Coupling matrix", self.show_matrix, "Ctrl+K")
        add(analysis, "Supermodes", self.show_supermodes, "Ctrl+M")
        add(analysis, "Sweep", self.show_sweep, "Ctrl+R")
        add(analysis, "Propagation", self.show_propagation, "Ctrl+P")
        menu.add_cascade(label="Analysis", menu=analysis)

        help_menu = tk.Menu(menu)
        add(
            help_menu,
            "Keyboard shortcuts",
            lambda: messagebox.showinfo("Keyboard shortcuts", SHORTCUTS, parent=self.root),
        )
        add(
            help_menu,
            "About",
            lambda: messagebox.showinfo(
                "About",
                f"MCF Builder {__version__}\nInteractive multicore fibre designer.",
                parent=self.root,
            ),
        )
        menu.add_cascade(label="Help", menu=help_menu)

    def _build_toolbar(self) -> None:
        bar = ttk.Frame(self.root, padding=(10, 8))
        bar.grid(row=0, column=0, sticky="ew")

        ttk.Label(bar, text="Design mode").pack(side="left", padx=(2, 8))
        tips = {
            "topology": "Couplings are entered by hand; positions are only for drawing",
            "geometry": "Cores have a radius and index; couplings (1/m) are computed",
        }
        for mode in DesignMode:
            button = ttk.Radiobutton(
                bar,
                text=mode.value.capitalize(),
                value=mode.value,
                variable=self.mode,
                style=theme.TOGGLE,
                command=self.on_mode_change,
            )
            button.pack(side="left", padx=1)
            Tooltip(button, tips[mode.value])
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=12)
        lattice = ttk.Button(bar, text="Generate lattice…", command=self.open_lattice_dialog)
        lattice.pack(side="left")
        Tooltip(lattice, "Hexagonal, square, ring or line arrangements (Ctrl+L)")

        for label, command, tip, style in [
            (
                "Propagation",
                self.show_propagation,
                "Launch light and watch power move between cores (Ctrl+P)",
                theme.ACCENT,
            ),
            (
                "Sweep",
                self.show_sweep,
                "How couplings and supermodes change with λ, pitch, radius or index (Ctrl+R)",
                "TButton",
            ),
            (
                "Supermodes",
                self.show_supermodes,
                "Eigenmodes of the coupled cores (Ctrl+M)",
                "TButton",
            ),
            (
                "Coupling matrix",
                self.show_matrix,
                "Heatmap and table of the matrix (Ctrl+K)",
                "TButton",
            ),
        ]:
            button = ttk.Button(bar, text=label, command=command, style=style)
            button.pack(side="right", padx=(6, 0))
            Tooltip(button, tip)
            if label == "Sweep":
                self.sweep_button = button
        ttk.Label(bar, text="Analyse", style="Muted.TLabel").pack(side="right", padx=(0, 4))
        ttk.Separator(self.root).grid(row=1, column=0, sticky="ew")

    def _build_body(self) -> None:
        body = ttk.Frame(self.root)
        body.grid(row=2, column=0, sticky="nsew")
        body.rowconfigure(0, weight=1)
        body.columnconfigure(2, weight=1)

        tools = ttk.Frame(body, padding=(10, 12))
        tools.grid(row=0, column=0, sticky="ns")
        ttk.Label(tools, text="Tools", style="Section.TLabel").pack(anchor="w", pady=(0, 6))
        self.tool_buttons = {}
        for key, label, shortcut, tip in TOOLS:
            button = ttk.Radiobutton(
                tools, text=label, value=key, variable=self.tool, style=theme.TOGGLE, width=14
            )
            button.pack(fill="x", pady=2)
            Tooltip(button, f"{tip}  ({shortcut})")
            self.tool_buttons[key] = button
        ttk.Separator(tools).pack(fill="x", pady=12)
        ttk.Label(tools, text="View", style="Section.TLabel").pack(anchor="w", pady=(0, 6))
        ttk.Button(tools, text="Fit view", command=self.fit_view).pack(fill="x", pady=2)
        ttk.Checkbutton(
            tools,
            text="Snap to grid",
            variable=self.view.snap,
            command=lambda: self.canvas.update_grid(),
        ).pack(anchor="w", pady=2)
        ttk.Separator(tools).pack(fill="x", pady=12)
        row = ttk.Frame(tools)
        row.pack(fill="x")
        self.undo_button = ttk.Button(row, text="Undo", width=6, command=self.undo)
        self.redo_button = ttk.Button(row, text="Redo", width=6, command=self.redo)
        self.undo_button.pack(side="left", expand=True, fill="x", padx=(0, 2))
        self.redo_button.pack(side="left", expand=True, fill="x", padx=(2, 0))
        ttk.Label(
            tools,
            text="Scroll to zoom\nMiddle-drag or Space+drag\nto pan\nRight-click for more\n"
            "Drag on empty space to\nselect several cores",
            style="Muted.TLabel",
            justify="left",
        ).pack(side="bottom", anchor="w")

        ttk.Separator(body, orient="vertical").grid(row=0, column=1, sticky="ns")
        self.canvas = DesignCanvas(body, self)
        self.canvas.grid(row=0, column=2, sticky="nsew")
        ttk.Separator(body, orient="vertical").grid(row=0, column=3, sticky="ns")
        self.panel = PropertiesPanel(body, self)
        self.panel.grid(row=0, column=4, sticky="ns")

    def _build_statusbar(self) -> None:
        ttk.Separator(self.root).grid(row=3, column=0, sticky="ew")
        bar = ttk.Frame(self.root)
        bar.grid(row=4, column=0, sticky="ew")
        self.status = ttk.Label(bar, style="Status.TLabel")
        self.status.pack(side="left")
        self.position = ttk.Label(bar, style="Status.TLabel", width=26, anchor="e")
        self.position.pack(side="right")

    def _bind_keys(self) -> None:
        def bind(sequence, action, single_key=False):
            """single_key: ignore while typing in a text field (also for Ctrl+C/V/A)."""

            def handler(event):
                if single_key and is_typing(event.widget):
                    return None
                action()
                return "break"

            self.root.bind(sequence, handler)

        arrows = {"Left": (-1, 0), "Right": (1, 0), "Up": (0, 1), "Down": (0, -1)}
        for key, (dx, dy) in arrows.items():
            bind(f"<{key}>", lambda dx=dx, dy=dy: self.nudge(dx, dy, 0.05), single_key=True)
            bind(f"<Shift-{key}>", lambda dx=dx, dy=dy: self.nudge(dx, dy, 0.5), single_key=True)
        bind("<Control-c>", self.copy, single_key=True)
        bind("<Control-v>", self.paste, single_key=True)
        bind("<Control-d>", self.duplicate, single_key=True)
        bind("<Control-a>", self.select_all, single_key=True)
        bind("<Control-t>", self.show_core_table)
        bind("<Control-r>", self.show_sweep)

        for key, _label, shortcut, _tip in TOOLS:
            bind(shortcut.lower(), lambda k=key: self.set_tool(k), single_key=True)
        for number, (key, *_rest) in enumerate(TOOLS, start=1):
            bind(str(number), lambda k=key: self.set_tool(k), single_key=True)
        bind("f", self.fit_view, single_key=True)
        bind("<Delete>", lambda: self.delete(self.selection), single_key=True)
        bind("<BackSpace>", lambda: self.delete(self.selection), single_key=True)
        bind("<Escape>", self.escape, single_key=True)
        bind("<Control-n>", self.new)
        bind("<Control-o>", self.open)
        bind("<Control-s>", self.save)
        bind("<Control-S>", self.save_as)
        bind("<Control-e>", self.export_figure)
        bind("<Control-z>", self.undo)
        bind("<Control-y>", self.redo)
        bind("<Control-Z>", self.redo)
        bind("<Control-l>", self.open_lattice_dialog)
        bind("<Control-k>", self.show_matrix)
        bind("<Control-m>", self.show_supermodes)
        bind("<Control-p>", self.show_propagation)

    # ── Cached analysis of the current design ────────────────────────────────

    def matrix(self):
        if self._matrix is None:
            try:
                self._matrix = physics.coupling_matrix(self.design)
            except ValueError as error:
                self.flash_error(str(error))
                n = self.design.n_cores
                self._matrix = physics.topology_matrix(n, {})
        return self._matrix

    def display_pairs(self):
        if self._pairs is None:
            self._pairs = physics.display_pairs(self.design, self.matrix())
        return self._pairs

    # ── Change handling ──────────────────────────────────────────────────────

    def record(self) -> None:
        """Snapshot the design for undo. Call before changing it."""
        self.history.record(self.design)

    def edit(self, change, *, refit: bool = False) -> None:
        """Apply `change(design)` as one undoable step."""
        self.record()
        change(self.design)
        self.changed(refit=refit)

    def changed(self, *, live: bool = False, refit: bool = False) -> None:
        """Bring every view up to date after the design changed.

        live=True is the cheap path used while dragging; analysis windows are
        refreshed once the drag ends.
        """
        self._matrix = self._pairs = None
        self.dirty = True
        if live:
            self.canvas.update_positions()
            self.panel.refresh(live=True)
            return
        self._refresh_all(refit=refit)
        self._schedule_notify()

    def _refresh_all(self, refit: bool = False) -> None:
        self._matrix = self._pairs = None
        if not self._selection_valid():
            self.selection = None
        self.mode.set(self.design.mode.value)
        geometry = self.design.is_geometry
        self.tool_buttons["coupling"].state(["disabled"] if geometry else ["!disabled"])
        self.sweep_button.state(["!disabled"] if geometry else ["disabled"])
        if geometry and self.tool.get() == "coupling":
            self.tool.set("select")
        if refit:
            self.canvas.fit_view()
        else:
            self.canvas.redraw()
        self.panel.refresh()
        self.undo_button.state(["!disabled"] if self.history.can_undo else ["disabled"])
        self.redo_button.state(["!disabled"] if self.history.can_redo else ["disabled"])
        name = self.path.name if self.path else "untitled"
        self.root.title(f"MCF Builder — {name}{' *' if self.dirty else ''}")
        self.set_hint()

    def _selection_valid(self) -> bool:
        s = self.selection
        if s is None:
            return True
        if not s.is_coupling:
            return max(s.core_indices) < self.design.n_cores
        if self.design.is_geometry:  # computed couplings exist between any two cores
            return max(s.key) < self.design.n_cores
        return s.key in self.design.couplings

    def _schedule_notify(self) -> None:
        """Update analysis windows once the edits pause (each new edit restarts the wait)."""
        if self._notify_job is not None:
            self.root.after_cancel(self._notify_job)
        self._notify_job = self.root.after(NOTIFY_DELAY_MS, self._notify)

    def _notify(self) -> None:
        self._notify_job = None
        for callback in list(self._listeners):
            callback()

    def subscribe(self, callback) -> None:
        self._listeners.append(callback)

    def unsubscribe(self, callback) -> None:
        if callback in self._listeners:
            self._listeners.remove(callback)

    def redraw(self) -> None:
        self.canvas.redraw()

    # ── Status bar ───────────────────────────────────────────────────────────

    def set_hint(self) -> None:
        if self._flash_job is not None:
            return
        tool = self.tool.get()
        hint = HINTS[tool]
        if tool == "coupling" and self.canvas.pending_core is not None:
            hint = (
                f"Now click the second core to couple with core {self.canvas.pending_core}"
                " · Esc to cancel"
            )
        self.status.configure(text=hint, style="Status.TLabel")

    def flash(self, message: str, error: bool = False) -> None:
        """Show a message in the status bar for a few seconds."""
        if self._flash_job is not None:
            self.root.after_cancel(self._flash_job)
        self.status.configure(
            text=("⚠ " if error else "") + message,
            style="StatusError.TLabel" if error else "Status.TLabel",
        )
        self._flash_job = self.root.after(5000, self._end_flash)

    def flash_error(self, message: str) -> None:
        self.flash(message, error=True)

    def _end_flash(self) -> None:
        self._flash_job = None
        self.set_hint()

    def show_position(self, x, y) -> None:
        if x is None:
            self.position.configure(text="")
            return
        unit = " µm" if self.design.is_geometry else ""
        self.position.configure(text=f"x = {x:.4g}{unit}   y = {y:.4g}{unit}")

    # ── Tools and selection ──────────────────────────────────────────────────

    def set_tool(self, tool: str) -> None:
        if tool == "coupling" and self.design.is_geometry:
            self.flash("Couplings are computed from the core geometry in geometry mode.")
            return
        self.tool.set(tool)

    def _on_tool_change(self) -> None:
        self.canvas.cancel_pending()
        self.canvas.refresh_cursor()
        self.set_hint()

    def select(self, selection: Selection | None) -> None:
        self.selection = selection
        self.canvas.show_overlay()  # the layers below do not depend on the selection
        self.panel.refresh()

    def focus_properties(self) -> None:
        self.panel.focus_first()

    def escape(self) -> None:
        if self.canvas.pending_core is not None:
            self.canvas.cancel_pending()
            self.set_hint()
        else:
            self.select(None)

    # ── Edits ────────────────────────────────────────────────────────────────

    def add_core(self, x: float, y: float) -> None:
        self.record()
        index = self.design.add_core(x, y)
        self.selection = Selection.core(index)
        self.changed()

    def add_coupling(self, i: int, j: int) -> None:
        key = (min(i, j), max(i, j))
        if key not in self.design.couplings:
            self.edit(lambda d: d.set_coupling(i, j, d.default_coupling))
            self.flash(
                f"Coupling {key[0]}–{key[1]} added with κ = "
                f"{self.design.default_coupling:g}. Edit it in the panel on the right."
            )
        self.select(Selection.coupling(i, j))
        self.set_hint()

    def delete(self, selection: Selection | None) -> None:
        if selection is None:
            return
        if selection.is_coupling and self.design.is_geometry:
            self.flash("Couplings are computed in geometry mode: move or edit the cores instead.")
            return
        self.record()
        if selection.is_coupling:
            self.design.remove_coupling(*selection.key)
        else:
            self.design.remove_cores(selection.core_indices)
        self.selection = None
        self.changed()

    def on_mode_change(self) -> None:
        mode = DesignMode(self.mode.get())
        if mode != self.design.mode:
            self.edit(lambda d: d.set_mode(mode), refit=True)

    def apply_defaults_to_all(self) -> None:
        g = self.design.geometry

        def apply(design):
            for core in design.cores:
                core.radius_um, core.n_core = g.default_radius_um, g.default_n_core

        self.edit(apply)

    def open_lattice_dialog(self) -> None:
        LatticeDialog(self.root, self.design, self.add_lattice)

    def add_lattice(self, lattice, kappa: float, replace: bool) -> None:
        def apply(design: FiberDesign):
            if replace:
                design.clear()
            offset_x = 0.0
            if design.n_cores:
                offset_x = (
                    design.positions()[:, 0].max()
                    - lattice.positions[:, 0].min()
                    + 2 * design.pitch
                )
            first = design.n_cores
            for x, y in lattice.positions:
                design.add_core(x + offset_x, y)
            for i, j in lattice.edges:
                design.set_coupling(first + i, first + j, kappa)

        self.selection = None
        self.edit(apply, refit=True)

    def clear_all(self) -> None:
        if self.design.n_cores and messagebox.askyesno(
            "Clear all", "Remove every core and coupling? (You can undo this.)", parent=self.root
        ):
            self.selection = None
            self.edit(lambda d: d.clear())

    def undo(self) -> None:
        self._restore(self.history.undo(self.design), "Nothing to undo.")

    def redo(self) -> None:
        self._restore(self.history.redo(self.design), "Nothing to redo.")

    def _restore(self, design: FiberDesign | None, empty_message: str) -> None:
        if design is None:
            self.flash(empty_message)
            return
        self.design = design
        self.canvas.cancel_pending()
        self.changed()

    def fit_view(self) -> None:
        self.canvas.fit_view()

    # ── Files ────────────────────────────────────────────────────────────────

    def _confirm_discard(self) -> bool:
        """Ask to save unsaved work. Returns False if the user cancels."""
        if not self.dirty or self.design.n_cores == 0:
            return True
        answer = messagebox.askyesnocancel(
            "Unsaved changes", "Save the current design first?", parent=self.root
        )
        if answer is None:
            return False
        return self.save() if answer else True

    def new(self) -> None:
        if self._confirm_discard():
            self._load(FiberDesign(), None)

    def open(self) -> None:
        if not self._confirm_discard():
            return
        name = filedialog.askopenfilename(parent=self.root, filetypes=FILE_TYPES)
        if not name:
            return
        try:
            design = FiberDesign.load(name)
            physics.check_design(design)
        except (OSError, ValueError, TypeError, KeyError) as error:
            messagebox.showerror("Could not open file", str(error), parent=self.root)
            return
        self._load(design, Path(name))

    def _load(self, design: FiberDesign, path: Path | None) -> None:
        # Analysis windows read their settings from the design when they open.
        for window in list(self.windows.values()):
            if window.winfo_exists():
                window.close()
        self.design, self.path, self.selection = design, path, None
        self.history.reset()
        self.dirty = False
        self._refresh_all(refit=True)
        self._schedule_notify()

    def save(self) -> bool:
        if self.path is None:
            return self.save_as()
        try:
            self.design.save(self.path)
        except OSError as error:
            messagebox.showerror("Could not save", str(error), parent=self.root)
            return False
        self.dirty = False
        self._refresh_all()
        self.flash(f"Saved {self.path.name}")
        return True

    def save_as(self) -> bool:
        name = filedialog.asksaveasfilename(
            parent=self.root, defaultextension=".json", filetypes=FILE_TYPES
        )
        if not name:
            return False
        self.path = Path(name)
        return self.save()

    def export_figure(self) -> None:
        name = filedialog.asksaveasfilename(
            parent=self.root,
            defaultextension=".png",
            filetypes=[("PNG image", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")],
        )
        if name:
            self.canvas.export(name)
            self.flash(f"Figure saved to {Path(name).name}")

    def quit(self) -> None:
        if self._confirm_discard():
            self.root.destroy()

    # ── Analysis windows ─────────────────────────────────────────────────────

    def _open_window(self, key: str, window_class) -> None:
        if self.design.n_cores == 0:
            self.flash("Add some cores first.")
            return
        window = self.windows.get(key)
        if window is not None and window.winfo_exists():
            window.deiconify()
            window.lift()
            window.focus_force()
            return
        before = set(self.root.winfo_children())
        try:
            self.windows[key] = window_class(self)
        except Exception:
            # Remove the half-built window, then let the error dialog explain.
            for widget in set(self.root.winfo_children()) - before:
                if isinstance(widget, tk.Toplevel):
                    widget.destroy()
            raise

    def show_matrix(self) -> None:
        from .matrix_window import MatrixWindow

        self._open_window("matrix", MatrixWindow)

    def show_supermodes(self) -> None:
        from .supermode_window import SupermodeWindow

        self._open_window("supermodes", SupermodeWindow)

    def show_propagation(self) -> None:
        from .propagation_window import PropagationWindow

        self._open_window("propagation", PropagationWindow)

    def show_sweep(self) -> None:
        if not self.design.is_geometry:
            self.flash("Sweeps use the physical core model: switch to geometry mode first.")
            return
        from .sweep_window import SweepWindow

        self._open_window("sweep", SweepWindow)

    def show_core_table(self) -> None:
        window = self.windows.get("core_table")
        if window is not None and window.winfo_exists():
            window.lift()
            return
        from .core_table import CoreTableWindow

        self.windows["core_table"] = CoreTableWindow(self)

    def analysis_changed(self) -> None:
        """An analysis window changed its saved settings: the file has unsaved changes."""
        if not self.dirty:
            self.dirty = True
            name = self.path.name if self.path else "untitled"
            self.root.title(f"MCF Builder — {name} *")

    # ── Selection editing (copy, paste, nudge, group transforms) ─────────────

    def selected_cores(self) -> tuple[int, ...]:
        return self.selection.core_indices if self.selection is not None else ()

    def select_all(self) -> None:
        self.select(Selection.cores(range(self.design.n_cores)))

    def copy(self) -> None:
        indices = self.selected_cores()
        if not indices:
            self.flash("Select one or more cores to copy.")
            return
        position = {old: new for new, old in enumerate(indices)}
        cores = [copy.deepcopy(self.design.cores[i]) for i in indices]
        couplings = {
            (position[i], position[j]): k
            for (i, j), k in self.design.couplings.items()
            if i in position and j in position
        }
        self._clipboard, self._pastes = (cores, couplings), 0
        self.flash(f"Copied {len(cores)} core(s).")

    def paste(self) -> None:
        if self._clipboard is None:
            self.flash("Nothing to paste: copy some cores first (Ctrl+C).")
            return
        cores, couplings = self._clipboard
        self._pastes += 1
        xs = [c.x for c in cores]
        shift = (max(xs) - min(xs) + self.design.pitch) * self._pastes  # place to the right

        def apply(design: FiberDesign):
            first = len(design.cores)
            for core in cores:
                new = copy.deepcopy(core)
                new.x += shift
                design.cores.append(new)
            for (i, j), k in couplings.items():
                design.set_coupling(first + i, first + j, k)

        first = self.design.n_cores
        self.edit(apply)
        self.select(Selection.cores(range(first, self.design.n_cores)))

    def duplicate(self) -> None:
        self.copy()
        if self.selected_cores():
            self.paste()

    def nudge(self, dx: int, dy: int, fraction: float) -> None:
        """Move the selected cores by a fraction of the pitch (arrow keys)."""
        indices = self.selected_cores()
        if not indices:
            return
        step = fraction * self.design.pitch

        def apply(design: FiberDesign):
            for i in indices:
                design.cores[i].x += dx * step
                design.cores[i].y += dy * step

        self.edit(apply)

    def transform_selection(self, *, shift=(0.0, 0.0), angle_deg=0.0, scale=1.0) -> None:
        """Move, rotate (counter-clockwise) and scale the selected cores about their centre."""
        indices = self.selected_cores()
        if not indices:
            return
        xy = self.design.positions()[list(indices)]
        centre = xy.mean(axis=0)
        theta = np.deg2rad(angle_deg)
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        new = (xy - centre) @ rotation.T * scale + centre + np.asarray(shift)

        def apply(design: FiberDesign):
            for i, (x, y) in zip(indices, new):
                design.move_core(i, float(x), float(y))

        self.edit(apply)

    def align_selection(self, axis: str) -> None:
        """Line the selected cores up horizontally (same y) or vertically (same x)."""
        indices = self.selected_cores()
        if len(indices) < 2:
            return
        mean_x, mean_y = self.design.positions()[list(indices)].mean(axis=0)

        def apply(design: FiberDesign):
            for i in indices:
                if axis == "horizontal":
                    design.cores[i].y = float(mean_y)
                else:
                    design.cores[i].x = float(mean_x)

        self.edit(apply)

    def set_for_selection(self, attribute: str, value: float) -> None:
        """Give every selected core the same radius or index."""
        indices = self.selected_cores()

        def apply(design: FiberDesign):
            for i in indices:
                setattr(design.cores[i], attribute, value)

        self.edit(apply)

    def show_context_menu(self, tk_event, hit: Selection | None) -> None:
        """Right-click menu on the canvas. Clicking an unselected item selects it first."""
        if hit is not None and hit.is_core and hit.key not in self.selected_cores():
            self.select(hit)
        elif hit is not None and hit.is_coupling:
            self.select(hit)
        has_cores = bool(self.selected_cores())
        entries = [
            ("Copy", self.copy, "Ctrl+C", has_cores),
            ("Paste", self.paste, "Ctrl+V", self._clipboard is not None),
            ("Duplicate", self.duplicate, "Ctrl+D", has_cores),
            ("Delete", lambda: self.delete(self.selection), "Del", self.selection is not None),
            None,
            ("Select all", self.select_all, "Ctrl+A", self.design.n_cores > 0),
            ("Core table…", self.show_core_table, "Ctrl+T", True),
            ("Fit view", self.fit_view, "F", True),
        ]
        menu = tk.Menu(self.root)
        for entry in entries:
            if entry is None:
                menu.add_separator()
                continue
            label, command, accelerator, enabled = entry
            menu.add_command(
                label=label,
                command=command,
                accelerator=accelerator,
                state="normal" if enabled else "disabled",
            )
        menu.tk_popup(tk_event.x_root, tk_event.y_root)
