"""Application entry point."""

import tkinter as tk

from .. import plotting
from . import errors, theme
from .main_window import MainWindow


def main() -> None:
    theme.enable_high_dpi()
    root = tk.Tk()
    errors.install(root)
    root.withdraw()  # avoid a flash of the unstyled window
    theme.apply_theme(root)
    plotting.apply_style()
    MainWindow(root)
    root.deiconify()
    root.mainloop()
