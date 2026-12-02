"""Show unexpected errors in a window instead of failing silently.

Tkinter normally prints errors from button clicks and timers to the console,
which is invisible when the app is started without one (double-click, IDEs).
The full report is also appended to a log file in the temporary folder.
"""

from __future__ import annotations

import sys
import tempfile
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import ttk

from .. import __version__

LOG_FILE = Path(tempfile.gettempdir()) / "mcf_builder_errors.log"


def install(root: tk.Tk) -> None:
    root.report_callback_exception = lambda *exc: report(root, *exc)


def report(root: tk.Tk, exc_type, exc, tb) -> None:
    details = "".join(traceback.format_exception(exc_type, exc, tb))
    import matplotlib
    import numpy

    header = (
        f"MCF Builder {__version__} · Python {sys.version.split()[0]} · {sys.platform} · "
        f"Tk {root.tk.call('info', 'patchlevel')} · NumPy {numpy.__version__} · "
        f"Matplotlib {matplotlib.__version__}"
    )
    text = f"{header}\n{time.strftime('%Y-%m-%d %H:%M:%S')}\n\n{details}"
    if sys.stderr is not None:  # None in a windowed .exe
        print(text, file=sys.stderr)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")
    except OSError:
        pass
    ErrorDialog(root, f"{exc_type.__name__}: {exc}", text)


class ErrorDialog(tk.Toplevel):
    def __init__(self, root, summary: str, details: str):
        super().__init__(root)
        self.title("Something went wrong")
        self.geometry("720x420")
        body = ttk.Frame(self, padding=14)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=summary, style="Section.TLabel", wraplength=680).pack(anchor="w")
        ttk.Label(
            body,
            text=f"The details below are also saved in {LOG_FILE}. "
            "Copy them when reporting the problem.",
            style="Muted.TLabel",
            wraplength=680,
        ).pack(anchor="w", pady=(4, 8))
        text = tk.Text(body, wrap="none", height=12, font="TkFixedFont")
        text.insert("1.0", details)
        text.configure(state="disabled")
        text.pack(fill="both", expand=True)
        buttons = ttk.Frame(body)
        buttons.pack(fill="x", pady=(10, 0))
        ttk.Button(buttons, text="Close", command=self.destroy).pack(side="right")

        def copy():
            self.clipboard_clear()
            self.clipboard_append(details)

        ttk.Button(buttons, text="Copy details", command=copy).pack(side="right", padx=6)
