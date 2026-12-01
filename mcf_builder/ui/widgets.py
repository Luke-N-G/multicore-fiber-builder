"""Small reusable widgets: tooltips, numeric fields, embedded figures."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

TYPING_WIDGETS = ("Entry", "TEntry", "Spinbox", "TSpinbox", "TCombobox", "Text", "Listbox")


def is_typing(widget) -> bool:
    """True if keyboard focus is in a text field (so single-key shortcuts must not fire)."""
    try:
        return widget is not None and widget.winfo_class() in TYPING_WIDGETS
    except (tk.TclError, AttributeError, KeyError):
        return False


class Tooltip:
    """Shows a short help text when the mouse rests on a widget."""

    def __init__(self, widget: tk.Widget, text: str, delay_ms: int = 500):
        self.widget, self.text, self.delay_ms = widget, text, delay_ms
        self._job = None
        self._tip = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _event=None):
        self._cancel()
        self._job = self.widget.after(self.delay_ms, self._show)

    def _cancel(self):
        if self._job:
            self.widget.after_cancel(self._job)
            self._job = None

    def _show(self):
        x = self.widget.winfo_rootx() + 12
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self._tip = tk.Toplevel(self.widget)
        self._tip.wm_overrideredirect(True)
        self._tip.wm_geometry(f"+{x}+{y}")
        tk.Label(
            self._tip,
            text=self.text,
            justify="left",
            background="#2b2b2b",
            foreground="#ffffff",
            padx=8,
            pady=4,
            wraplength=320,
        ).pack()

    def _hide(self, _event=None):
        self._cancel()
        if self._tip is not None:
            self._tip.destroy()
            self._tip = None


class NumberField:
    """Label, entry and unit on one grid row.

    `on_commit(value)` runs when the user presses Enter or leaves the field with a
    changed, valid number. `check(value)` may return an error message to reject it.
    """

    def __init__(
        self,
        parent: tk.Widget,
        row: int,
        label: str,
        unit: str = "",
        *,
        on_commit: Callable[[float], None],
        check: Callable[[float], str | None] | None = None,
        report: Callable[[str], None] | None = None,
        fmt: str = "{:.6g}",
        width: int = 10,
    ):
        self.on_commit, self.check, self.report, self.fmt = on_commit, check, report, fmt
        self.value: float | None = None
        self.var = tk.StringVar()
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
        self.entry = ttk.Entry(parent, textvariable=self.var, width=width, justify="right")
        self.entry.grid(row=row, column=1, sticky="ew", padx=(6, 4), pady=2)
        self.unit_label = ttk.Label(parent, text=unit, style="Muted.TLabel")
        self.unit_label.grid(row=row, column=2, sticky="w")
        self.entry.bind("<Return>", self._commit)
        self.entry.bind("<KP_Enter>", self._commit)
        self.entry.bind("<FocusOut>", self._commit)
        self.entry.bind("<Escape>", lambda e: self.set(self.value, force=True))

    def set(self, value: float | None, force: bool = False) -> None:
        """Show a value (skipped while the user is typing in this field)."""
        self.value = value
        if force or self.entry.focus_get() is not self.entry:
            self.var.set("" if value is None else self.fmt.format(value))
            self.entry.state(["!invalid"])

    def _commit(self, event=None):
        if not self.entry.winfo_exists():
            return
        text = self.var.get().strip().replace(",", ".")
        if self.value is not None and text == self.fmt.format(self.value):
            self.entry.state(["!invalid"])
            return  # unchanged (avoids replacing a value by its rounded display)
        try:
            value = float(text)
            error = self.check(value) if self.check else None
        except ValueError:
            error = f"'{text}' is not a number."
        if error:
            if self.report:
                self.report(error)
            if event is not None and event.type == tk.EventType.FocusOut:
                self.set(self.value, force=True)  # leaving the field: restore last value
            else:
                self.entry.state(["invalid"])
            return
        self.entry.state(["!invalid"])
        if self.value is None or value != self.value:
            self.value = value
            self.on_commit(value)


def positive(value: float) -> str | None:
    return None if value > 0 else "The value must be positive."


class FigurePanel(ttk.Frame):
    """A Matplotlib Figure embedded in a Tk frame."""

    def __init__(self, parent, figsize=(5, 4), **figure_kwargs):
        super().__init__(parent)
        self.figure = Figure(figsize=figsize, **figure_kwargs)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def draw(self) -> None:
        self.canvas.draw_idle()


def set_enabled(widget: tk.Widget, enabled: bool) -> None:
    widget.state(["!disabled"] if enabled else ["disabled"])
