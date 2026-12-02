"""Small reusable widgets: tooltips, numeric fields, embedded figures."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from tkinter import ttk
from types import SimpleNamespace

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
        self.label = ttk.Label(parent, text=label)
        self.label.grid(row=row, column=0, sticky="w", pady=2)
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
        if not text and self.value is None:
            return  # an empty field showing "no common value": nothing to apply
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


def fit_figure_to_widget(canvas: FigureCanvasTkAgg) -> None:
    """Make the figure exactly as large as the Tk widget that shows it.

    On Windows with display scaling, Matplotlib rescales the figure when the
    window first appears but can use a stale widget size, so the drawing is
    clipped until the window is resized. Re-syncing after layout fixes that.
    """
    widget = canvas.get_tk_widget()
    if not widget.winfo_exists():
        return
    width, height = widget.winfo_width(), widget.winfo_height()
    if width > 1 and height > 1 and (width, height) != canvas.get_width_height(physical=True):
        canvas.resize(SimpleNamespace(width=width, height=height))


def keep_figure_fitted(canvas: FigureCanvasTkAgg, on_fitted: Callable | None = None) -> None:
    """Re-sync the figure size whenever its widget is shown (see fit_figure_to_widget)."""
    widget = canvas.get_tk_widget()

    def sync():
        fit_figure_to_widget(canvas)
        if on_fitted is not None:
            on_fitted()

    def on_map(_event):
        widget.after_idle(sync)  # once the window has its final layout
        widget.after(250, sync)  # and again in case the window manager was slow

    widget.bind("<Map>", on_map, add="+")


class FigurePanel(ttk.Frame):
    """A Matplotlib Figure embedded in a Tk frame."""

    def __init__(self, parent, figsize=(5, 4), **figure_kwargs):
        super().__init__(parent)
        self.figure = Figure(figsize=figsize, **figure_kwargs)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        keep_figure_fitted(self.canvas)

    def draw(self) -> None:
        self.canvas.draw_idle()


class ScrollableFrame(ttk.Frame):
    """A vertical strip whose `content` scrolls when it is taller than the window.

    The scrollbar only appears when needed; the mouse wheel scrolls while the
    pointer is over the strip.
    """

    def __init__(self, parent, width: int, padding=0):
        super().__init__(parent)
        background = ttk.Style(self).lookup("TFrame", "background") or None
        self.canvas = tk.Canvas(
            self, width=width, highlightthickness=0, borderwidth=0, background=background
        )
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.content = ttk.Frame(self.canvas, padding=padding)
        self._window = self.canvas.create_window(0, 0, window=self.content, anchor="nw")
        self.content.bind("<Configure>", self._layout)
        self.canvas.bind("<Configure>", self._layout)
        self.bind("<Enter>", lambda e: self._bind_wheel(True))
        self.bind("<Leave>", lambda e: self._bind_wheel(False))

    def _layout(self, _event=None) -> None:
        self.canvas.itemconfigure(self._window, width=self.canvas.winfo_width())
        self.canvas.configure(scrollregion=(0, 0, 0, self.content.winfo_reqheight()))
        overflow = self.content.winfo_reqheight() > self.canvas.winfo_height()
        if overflow and not self.scrollbar.winfo_ismapped():
            self.scrollbar.pack(side="right", fill="y")
        elif not overflow and self.scrollbar.winfo_ismapped():
            self.scrollbar.pack_forget()
            self.canvas.yview_moveto(0)

    def _bind_wheel(self, active: bool) -> None:
        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            if active:
                self.bind_all(sequence, self._on_wheel)
            else:
                self.unbind_all(sequence)

    def _on_wheel(self, event) -> None:
        if not self.scrollbar.winfo_ismapped():
            return
        if getattr(event, "num", None) in (4, 5):
            step = -1 if event.num == 4 else 1
        else:
            step = -1 if event.delta > 0 else 1
        self.canvas.yview_scroll(step * 2, "units")


class Collapsible(ttk.Frame):
    """A section whose `body` is hidden until its "▸ title" header is clicked."""

    def __init__(self, parent, title: str, open_: bool = False):
        super().__init__(parent)
        self.title, self.open = title, open_
        self.header = ttk.Label(self, cursor="hand2", style="Muted.TLabel")
        self.header.pack(anchor="w")
        self.header.bind("<Button-1>", lambda e: self.toggle())
        self.body = ttk.Frame(self)
        self._update()

    def toggle(self) -> None:
        self.open = not self.open
        self._update()

    def _update(self) -> None:
        self.header.configure(text=("▾ " if self.open else "▸ ") + self.title)
        if self.open:
            self.body.pack(fill="x", pady=(4, 0))
        else:
            self.body.pack_forget()


def set_enabled(widget: tk.Widget, enabled: bool) -> None:
    widget.state(["!disabled"] if enabled else ["disabled"])
