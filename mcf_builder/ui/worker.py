"""Run long calculations in a background thread so the window stays responsive.

The calculation receives a `progress(fraction)` callback. Calling it records
the progress and raises physics.Cancelled once the job has been cancelled, so
long loops stop at their next progress report. Results are handed back on the
Tk thread (polled with `after`): calculations never touch widgets.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from ..physics import Cancelled

POLL_MS = 40


class Worker:
    """One calculation at a time; starting a new one cancels the previous one."""

    def __init__(self, widget):
        self.widget = widget
        self._job = None  # the running _Job, if any
        self._poll_job = None

    @property
    def busy(self) -> bool:
        return self._job is not None

    @property
    def progress(self) -> float:
        return self._job.progress if self._job else 0.0

    def start(
        self,
        calculation: Callable[[Callable[[float], None]], object],
        on_done: Callable[[object], None],
        on_error: Callable[[BaseException], bool] | None = None,
        on_progress: Callable[[float], None] | None = None,
    ) -> None:
        """Run `calculation(progress)` in a thread, then `on_done(result)` on the Tk thread.

        `on_error(exception)` may return True if it handled the error; otherwise
        the error goes to the application's error dialog.
        """
        self.cancel()
        job = _Job(calculation, on_done, on_error, on_progress)
        self._job = job
        job.thread.start()
        if self._poll_job is None:
            self._poll_job = self.widget.after(POLL_MS, self._poll)

    def cancel(self) -> None:
        if self._job is not None:
            self._job.cancelled.set()
            self._job = None

    def _poll(self) -> None:
        self._poll_job = None
        job = self._job
        if job is None or not self.widget.winfo_exists():
            return
        if job.thread.is_alive():
            if job.on_progress:
                job.on_progress(job.progress)
            self._poll_job = self.widget.after(POLL_MS, self._poll)
            return
        self._job = None
        if job.error is None:
            job.on_done(job.result)
        elif not isinstance(job.error, Cancelled):
            if not (job.on_error and job.on_error(job.error)):
                error = job.error
                self.widget._root().report_callback_exception(
                    type(error), error, error.__traceback__
                )


class _Job:
    def __init__(self, calculation, on_done, on_error, on_progress):
        self.on_done, self.on_error, self.on_progress = on_done, on_error, on_progress
        self.cancelled = threading.Event()
        self.progress = 0.0
        self.result = None
        self.error: BaseException | None = None

        def report(fraction: float) -> None:
            if self.cancelled.is_set():
                raise Cancelled
            self.progress = float(fraction)

        def run() -> None:
            try:
                self.result = calculation(report)
            except BaseException as error:  # handed to the Tk thread
                self.error = error

        self.thread = threading.Thread(target=run, daemon=True)
