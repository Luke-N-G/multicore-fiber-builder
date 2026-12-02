"""Start-up check for packaged builds:  MCF-Builder.exe --self-test [report.txt]

Opens the main window, builds a small geometry design, opens every analysis
window (field pictures and a nonlinear pulse included, so SciPy, Matplotlib
and the theme files are all exercised), then closes. The exit code is 0 if
nothing failed; the report file says what was checked. Used by the release
workflow to check that the .exe really starts before it is published.
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

from .. import __version__, lattices
from . import app as app_module
from . import theme

TIMEOUT_S = 120


class SelfTest:
    def __init__(self, root, app, report_path: str | None):
        self.root, self.app = root, app
        self.report = Path(report_path or "mcf_builder_self_test.txt")
        self.lines = [f"MCF Builder {__version__} self-test · Python {sys.version.split()[0]}"]
        self.failed = self.done = False
        self.start = time.monotonic()
        root.report_callback_exception = self._callback_error
        self.steps = iter(
            [
                self._check_theme,
                self._build_design,
                app.show_matrix,
                app.show_supermodes,
                self._supermode_fields,
                app.show_sweep,
                app.show_core_table,
                app.show_propagation,
                self._pulse,
            ]
        )
        root.after(300, self._next)

    @property
    def exit_code(self) -> int:
        return 1 if self.failed else 0

    def _log(self, text: str) -> None:
        self.lines.append(text)

    def _callback_error(self, exc_type, exc, tb) -> None:
        self.failed = True
        self._log("".join(traceback.format_exception(exc_type, exc, tb)))
        self._finish()

    def _next(self) -> None:
        if self.failed:
            return
        step = next(self.steps, None)
        if step is None:
            self._wait_for_pulse()
            return
        try:
            step()
            self._log(f"ok    {getattr(step, '__name__', step).lstrip('_')}")
        except Exception:
            self.failed = True
            self._log(f"FAIL  {getattr(step, '__name__', step)}\n{traceback.format_exc()}")
            self._finish()
            return
        self.root.after(200, self._next)

    def _check_theme(self) -> None:
        """In a packaged build, the theme and icon files must have been included."""
        frozen = getattr(sys, "frozen", False)
        icon = app_module.ICON_ICO if sys.platform == "win32" else app_module.ICON_PNG
        self._log(f"      theme: {'sv-ttk' if theme.HAS_SV_TTK else 'built-in'}")
        self._log(f"      icon: {icon.name} {'found' if icon.exists() else 'missing'}")
        if frozen and not theme.HAS_SV_TTK:
            raise RuntimeError("The sv-ttk theme files were not included in the build.")
        if frozen and not icon.exists():
            raise RuntimeError(f"{icon.name} was not included in the build.")

    def _build_design(self) -> None:
        self.app.mode.set("geometry")
        self.app.on_mode_change()
        self.app.add_lattice(lattices.hexagonal(1, self.app.design.pitch), 1.0, True)

    def _supermode_fields(self) -> None:
        window = self.app.windows["supermodes"]
        window.display.set("field")
        window._on_display_change()

    def _pulse(self) -> None:
        window = self.app.windows["propagation"]
        window.nonlinear.set(True)
        window.power_w = 500.0
        window.signal.set("pulse")
        window._on_signal_change()

    def _wait_for_pulse(self) -> None:
        window = self.app.windows["propagation"]
        if window._run_job is not None or window.worker.busy:
            if time.monotonic() - self.start > TIMEOUT_S:
                self.failed = True
                self._log("FAIL  the pulse propagation did not finish in time")
                self._finish()
            else:
                self.root.after(200, self._wait_for_pulse)
            return
        if window.result_kind != "pulse":
            self.failed = True
            self._log("FAIL  no pulse result")
        else:
            self._log(f"ok    pulse propagation ({window.pulse_note.cget('text')})")
        self._finish()

    def _finish(self) -> None:
        if self.done:
            return
        self.done = True
        self._log(
            f"{'FAILED' if self.failed else 'PASSED'} in {time.monotonic() - self.start:.1f} s"
        )
        try:
            self.report.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        except OSError:
            pass
        self.root.after_idle(self.root.destroy)
