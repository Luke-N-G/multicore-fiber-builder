"""Look and feel: ttk theme, extra widget styles and high-DPI support."""

from __future__ import annotations

import sys
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

from .. import plotting

# Style used for toggle-like radio buttons (tool palette, segmented controls).
# Set by apply_theme(): sv-ttk's toggle style, or the built-in "Toolbutton".
TOGGLE = "Toolbutton"
ACCENT = "TButton"
HAS_SV_TTK = False


def enable_high_dpi() -> None:
    """Crisp rendering on high-DPI Windows screens. Call before creating Tk()."""
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass


def apply_theme(root: tk.Tk) -> None:
    global TOGGLE, ACCENT, HAS_SV_TTK
    try:
        import sv_ttk

        sv_ttk.set_theme("light")
        TOGGLE, ACCENT, HAS_SV_TTK = "Toggle.TButton", "Accent.TButton", True
    except Exception:  # sv-ttk missing or incompatible with this Tk: use a built-in theme
        style = ttk.Style(root)
        for name in ("vista", "clam"):
            if name in style.theme_names():
                style.theme_use(name)
                break

    style = ttk.Style(root)
    base = tkfont.nametofont("TkDefaultFont")
    size = base.cget("size")
    family = base.cget("family")
    style.configure("Heading.TLabel", font=(family, abs(size) + 3, "bold"))
    style.configure("Section.TLabel", font=(family, abs(size), "bold"))
    style.configure("Muted.TLabel", foreground=plotting.TEXT_SECONDARY)
    style.configure("Warning.TLabel", foreground=plotting.WARNING)
    style.configure("Status.TLabel", foreground=plotting.TEXT_SECONDARY, padding=(8, 3))
    style.configure("StatusError.TLabel", foreground=plotting.WARNING, padding=(8, 3))
    root.option_add("*tearOff", False)
