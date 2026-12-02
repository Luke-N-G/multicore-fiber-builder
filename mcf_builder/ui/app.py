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


def main(argv: list[str] | None = None) -> int:
    """Run the application; returns the exit code.

    `--self-test [report.txt]` opens every window, then quits (see self_test.py).
    """
    argv = sys.argv[1:] if argv is None else argv
    theme.enable_high_dpi()
    root = tk.Tk()
    errors.install(root)
    root.withdraw()  # avoid a flash of the unstyled window
    set_icon(root)
    theme.apply_theme(root)
    plotting.apply_style()
    window = MainWindow(root)
    test = None
    if argv and argv[0] == "--self-test":
        from .self_test import SelfTest

        test = SelfTest(root, window, argv[1] if len(argv) > 1 else None)
    root.deiconify()
    root.mainloop()
    return test.exit_code if test else 0
