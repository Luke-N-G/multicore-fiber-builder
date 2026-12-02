"""Application entry point."""

import sys
import tkinter as tk
from pathlib import Path

from .. import plotting
from . import errors, theme
from .main_window import MainWindow

ICON_PNG = Path(__file__).with_name("icon.png")
ICON_ICO = Path(__file__).with_name("icon.ico")  # all sizes, drawn for small sizes too


def set_icon(root: tk.Tk) -> None:
    """Window and taskbar icon for the main window and every window opened later."""
    try:
        if sys.platform == "win32":
            # Without its own ID, Windows groups the app under python.exe and shows
            # Python's icon in the taskbar.
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("mcf_builder")
            if ICON_ICO.exists():
                root.iconbitmap(default=str(ICON_ICO))
                return
        if ICON_PNG.exists():
            image = tk.PhotoImage(master=root, file=str(ICON_PNG))
            root.iconphoto(True, image)
            root._icon_image = image  # Tk forgets images nothing refers to
    except (tk.TclError, OSError, AttributeError):
        pass  # a missing icon is not worth stopping the program for


def main() -> None:
    theme.enable_high_dpi()
    root = tk.Tk()
    errors.install(root)
    root.withdraw()  # avoid a flash of the unstyled window
    set_icon(root)
    theme.apply_theme(root)
    plotting.apply_style()
    MainWindow(root)
    root.deiconify()
    root.mainloop()
