"""Sweep window: how couplings and supermodes change with one design parameter.

Left: parameter and range, what to plot, and a target finder ("which pitch
gives κ = 5 1/m?") whose answer can be applied to the design. Right: the plot.
Geometry mode only, since topology couplings have no physical parameters.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from matplotlib.lines import Line2D

from .. import plotting, sweeps
from .analysis import AnalysisWindow
from .widgets import FigurePanel, NumberField, ScrollableFrame
from .worker import Worker

MAX_COLOURED = len(plotting.SERIES)
SCALAR_UNITS = {"kappa": "1/m", "length": "m"}
QUICK_SWEEP = 200_000  # points × cores² below which a sweep runs without a thread


def default_range(design, parameter: str) -> tuple[float, float]:
    """A sensible range around the design's current value."""
    value = sweeps.current_value(design, parameter)
    if parameter == "wavelength":
        return value - 0.05, value + 0.05
    if parameter in ("pitch", "radius"):
        return value * 0.8, value * 1.2
    contrast = np.mean([c.n_core for c in design.cores]) - design.geometry.n_cladding
    if parameter == "n_core":
        return value - 0.5 * contrast, value + 0.5 * contrast
    return value - 0.5 * contrast, value + 0.5 * contrast  # n_cladding


class SweepWindow(AnalysisWindow):
    settings_key = "sweep"

    def __init__(self, app):
        super().__init__(app, "Sweep", "1180x700")
        saved = self.saved_settings()
        self.parameter = tk.StringVar(self, saved.get("parameter", "wavelength"))
        self.output = tk.StringVar(self, saved.get("output", "betas"))
        start, stop = default_range(self.design, self.parameter.get())
        self.start = saved.get("start", start)
        self.stop = saved.get("stop", stop)
        self.points = int(saved.get("points", 51))
        self.target = saved.get("target")
        self.solutions: list[float] = []
        self.result = None
        self.error = None
        self.worker = Worker(self)

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self._build_controls()
        self.plot = FigurePanel(self, figsize=(7, 5))
        self.plot.grid(row=0, column=1, sticky="nsew", padx=(0, 12), pady=(12, 0))
        status = ttk.Frame(self, padding=(0, 4, 12, 8))
        status.grid(row=1, column=1, sticky="ew")
        self.status = ttk.Label(status, style="Muted.TLabel")
        self.status.pack(side="left")
        self.cancel_button = ttk.Button(status, text="Cancel", command=self._cancel)
        self.refresh()

    # ── Layout ───────────────────────────────────────────────────────────────

    def _build_controls(self) -> None:
        side = ScrollableFrame(self, width=300, padding=(14, 12))
        side.grid(row=0, column=0, sticky="ns")
        box = side.content
        box.columnconfigure(1, weight=1)

        ttk.Label(box, text="Sweep", style="Section.TLabel").grid(row=0, column=0, sticky="w")
        labels = {key: p.label for key, p in sweeps.PARAMETERS.items()}
        self.parameter_box = ttk.Combobox(
            box, values=list(labels.values()), state="readonly", width=24
        )
        self.parameter_box.set(labels[self.parameter.get()])
        self.parameter_box.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(6, 4))
        self.parameter_box.bind("<<ComboboxSelected>>", lambda e: self._on_parameter())
        self.current_label = ttk.Label(box, style="Muted.TLabel")
        self.current_label.grid(row=2, column=0, columnspan=3, sticky="w")

        report = self.app.flash_error
        self.start_field = NumberField(box, 3, "From", "", on_commit=self._set_start, report=report)
        self.stop_field = NumberField(box, 4, "To", "", on_commit=self._set_stop, report=report)
        self.points_field = NumberField(
            box,
            5,
            "Points",
            "",
            on_commit=self._set_points,
            fmt="{:.0f}",
            report=report,
            check=lambda v: None if 3 <= v <= 1000 and v == int(v) else "Use 3–1000 points.",
        )
        ttk.Button(box, text="Range around current value", command=self._reset_range).grid(
            row=6, column=0, columnspan=3, sticky="w", pady=(4, 0)
        )

        ttk.Separator(box).grid(row=7, column=0, columnspan=3, sticky="ew", pady=12)
        ttk.Label(box, text="Plot", style="Section.TLabel").grid(row=8, column=0, sticky="w")
        self.output_frame = ttk.Frame(box)
        self.output_frame.grid(row=9, column=0, columnspan=3, sticky="w", pady=(4, 0))

        ttk.Separator(box).grid(row=10, column=0, columnspan=3, sticky="ew", pady=12)
        ttk.Label(box, text="Find a value", style="Section.TLabel").grid(
            row=11, column=0, columnspan=3, sticky="w"
        )
        self.target_note = ttk.Label(box, style="Muted.TLabel", wraplength=270, justify="left")
        self.target_note.grid(row=12, column=0, columnspan=3, sticky="w", pady=(2, 4))
        self.target_field = NumberField(
            box,
            13,
            "Target",
            "",
            on_commit=self._set_target,
            report=report,
            check=lambda v: None if v > 0 else "The target must be positive.",
        )
        self.solution_label = ttk.Label(box, wraplength=270, justify="left")
        self.solution_label.grid(row=14, column=0, columnspan=3, sticky="w", pady=(4, 0))
        self.apply_button = ttk.Button(box, text="Apply to design", command=self._apply)
        self.apply_button.grid(row=15, column=0, columnspan=3, sticky="w", pady=(4, 0))

        ttk.Separator(box).grid(row=16, column=0, columnspan=3, sticky="ew", pady=12)
        files = ttk.Frame(box)
        files.grid(row=17, column=0, columnspan=3, sticky="w")
        ttk.Button(
            files, text="Save figure…", command=lambda: self.save_figure(self.plot.figure)
        ).pack(side="left")
        ttk.Button(files, text="Export CSV…", command=self._export).pack(side="left", padx=6)
        self.live_note(box).grid(row=18, column=0, columnspan=3, sticky="w", pady=(10, 0))

    def _build_output_choices(self) -> None:
        for child in self.output_frame.winfo_children():
            child.destroy()
        available = sweeps.available_outputs(self.parameter.get())
        if self.output.get() not in available:
            self.output.set("betas")
        for key in available:
            ttk.Radiobutton(
                self.output_frame,
                text=sweeps.OUTPUTS[key],
                value=key,
                variable=self.output,
                command=self._on_output,
            ).pack(anchor="w", pady=1)
        if self.parameter.get() != "wavelength":
            ttk.Label(
                self.output_frame,
                text="Group delays need a wavelength sweep.",
                style="Muted.TLabel",
            ).pack(anchor="w", pady=(2, 0))

    # ── Settings ─────────────────────────────────────────────────────────────

    @property
    def unit(self) -> str:
        return sweeps.PARAMETERS[self.parameter.get()].unit

    def _store(self) -> None:
        self.save_settings(
            {
                "parameter": self.parameter.get(),
                "output": self.output.get(),
                "start": self.start,
                "stop": self.stop,
                "points": self.points,
                "target": self.target,
            }
        )

    def _on_parameter(self) -> None:
        label = self.parameter_box.get()
        key = next(k for k, p in sweeps.PARAMETERS.items() if p.label == label)
        self.parameter.set(key)
        self.start, self.stop = default_range(self.design, key)
        self.solutions = []
        self.refresh()

    def _on_output(self) -> None:
        self.solutions = []
        self._update_target_section()
        self._store()
        self._draw()

    def _reset_range(self) -> None:
        self.start, self.stop = default_range(self.design, self.parameter.get())
        self.refresh()

    def _set_start(self, value: float) -> None:
        self.start = value
        self.refresh()

    def _set_stop(self, value: float) -> None:
        self.stop = value
        self.refresh()

    def _set_points(self, value: float) -> None:
        self.points = int(value)
        self.refresh()

    def _set_target(self, value: float) -> None:
        self.target = value
        self._find()

    # ── Computation ──────────────────────────────────────────────────────────

    def refresh(self) -> None:
        if not self.design.is_geometry:
            self.close()  # the window only makes sense in geometry mode
            return
        self._build_output_choices()
        for field, value in ((self.start_field, self.start), (self.stop_field, self.stop)):
            field.set(value, force=True)
            field.unit_label.configure(text=self.unit)
        self.points_field.set(self.points, force=True)
        current = sweeps.current_value(self.design, self.parameter.get())
        self.current_label.configure(text=f"Current value: {current:.6g} {self.unit}".strip())
        values = np.linspace(min(self.start, self.stop), max(self.start, self.stop), self.points)
        parameter, output, target = self.parameter.get(), self.output.get(), self.target
        design = self.design.copy()  # the calculation may run while the design is edited

        def calculation(progress=None):
            result = sweeps.sweep(design, parameter, values, progress)
            solutions = []
            if target is not None and output in sweeps.SCALAR_OUTPUTS:
                solutions = sweeps.find_values(design, parameter, output, target, result)
            return result, solutions

        if self.points * design.n_cores**2 <= QUICK_SWEEP:
            self.worker.cancel()
            try:
                self._finish(calculation())
            except ValueError as error:
                self._failed(error)
            return
        self.apply_button.state(["disabled"])
        self.status.configure(text="Calculating…")
        self.cancel_button.pack(side="left", padx=(8, 0))
        self.worker.start(
            calculation,
            self._finish,
            on_error=self._failed,
            on_progress=lambda f: self.status.configure(text=f"Calculating… {100 * f:.0f}%"),
        )

    def _finish(self, outcome) -> None:
        self.result, solutions = outcome
        self.error = None
        self._done()
        self._update_target_section()
        self._show_solutions(solutions)
        self._store()
        self._draw()

    def _failed(self, error: BaseException) -> bool:
        """A value made a core non-guiding: explain in the plot."""
        if not isinstance(error, ValueError):
            return False
        self.result, self.error, self.solutions = None, str(error), []
        self._done()
        self._update_target_section()
        self._store()
        self._draw()
        return True

    def _done(self) -> None:
        self.status.configure(text="")
        self.cancel_button.pack_forget()

    def _cancel(self) -> None:
        self.worker.cancel()
        self.cancel_button.pack_forget()
        self.status.configure(text="Cancelled: the plot shows the previous sweep.")

    def close(self) -> None:
        self.worker.cancel()
        super().close()

    def _update_target_section(self) -> None:
        output = self.output.get()
        scalar = output in sweeps.SCALAR_OUTPUTS
        self.target_field.entry.state(["!disabled"] if scalar else ["disabled"])
        self.target_field.unit_label.configure(text=SCALAR_UNITS.get(output, ""))
        self.target_field.set(self.target, force=True)
        if scalar:
            name = sweeps.OUTPUTS[output].split(" (")[0].lower()
            self.target_note.configure(
                text=f"Which {sweeps.PARAMETERS[self.parameter.get()].label.lower()} gives "
                f"this {name}? Searched within the swept range."
            )
        else:
            self.target_note.configure(text="Choose κ or coupling length under Plot.")
            self.solution_label.configure(text="")
        self.apply_button.state(["!disabled"] if scalar and self.solutions else ["disabled"])

    def _find(self) -> None:
        output = self.output.get()
        if self.result is None or self.target is None or output not in sweeps.SCALAR_OUTPUTS:
            return
        solutions = sweeps.find_values(
            self.design, self.parameter.get(), output, self.target, self.result
        )
        self._show_solutions(solutions)
        self._store()
        self._draw()

    def _show_solutions(self, solutions: list[float]) -> None:
        self.solutions = solutions
        if self.target is None or self.output.get() not in sweeps.SCALAR_OUTPUTS:
            return
        if self.solutions:
            values = ", ".join(f"{v:.6g}" for v in self.solutions)
            self.solution_label.configure(text=f"Found: {values} {self.unit}".strip())
        else:
            self.solution_label.configure(
                text="Not reached within the swept range; widen the range."
            )
        self.apply_button.state(["!disabled"] if self.solutions else ["disabled"])

    def _apply(self) -> None:
        """Set the design to the solution closest to its current value (one undo step)."""
        if not self.solutions:
            return
        current = sweeps.current_value(self.design, self.parameter.get())
        best = min(self.solutions, key=lambda v: abs(v - current))
        parameter = self.parameter.get()
        self.app.edit(lambda d: sweeps.apply_value(d, parameter, best), refit=True)
        self.app.flash(f"{sweeps.PARAMETERS[parameter].label} set to {best:.6g} {self.unit}.")

    # ── Drawing ──────────────────────────────────────────────────────────────

    def _draw(self) -> None:
        fig = self.plot.figure
        fig.clear()
        ax = fig.add_axes([0.11, 0.11, 0.85, 0.8])
        parameter = sweeps.PARAMETERS[self.parameter.get()]
        ax.set_xlabel(
            f"{parameter.label} ({parameter.unit})" if parameter.unit else parameter.label
        )
        ax.set_ylabel(sweeps.OUTPUTS[self.output.get()])
        ax.grid(axis="y")
        if self.result is None:
            ax.text(
                0.5,
                0.5,
                f"Cannot compute this range:\n{self.error}",
                ha="center",
                va="center",
                transform=ax.transAxes,
                color=plotting.WARNING,
                wrap=True,
            )
            self.plot.draw()
            return
        x, y = self.result.values, self.result.output(self.output.get())
        if y.ndim == 1:
            ax.plot(x, y, color=plotting.CORE, lw=2)
        else:
            self._draw_modes(ax, x, y)
        current = sweeps.current_value(self.design, self.parameter.get())
        if x.min() <= current <= x.max():
            ax.axvline(current, color=plotting.TEXT_SECONDARY, lw=1, ls=(0, (4, 3)))
            ax.annotate(
                "current",
                (current, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(3, -12),
                textcoords="offset points",
                color=plotting.TEXT_SECONDARY,
                fontsize=8,
            )
        if self.output.get() in sweeps.SCALAR_OUTPUTS and self.target is not None:
            ax.axhline(self.target, color=plotting.SELECTION, lw=1, ls=(0, (4, 3)))
            ax.plot(
                self.solutions,
                [self.target] * len(self.solutions),
                "o",
                color=plotting.SELECTION,
                ms=8,
            )
        ax.set_xlim(x.min(), x.max())
        self.plot.draw()

    def _draw_modes(self, ax, x, y) -> None:
        """One line per supermode: all coloured up to 8, otherwise M0 highlighted."""
        n = y.shape[1]
        if n <= MAX_COLOURED:
            for m in range(n):
                ax.plot(x, y[:, m], color=plotting.SERIES[m], lw=1.8, label=f"M{m}")
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=min(n, 8), fontsize=8)
            return
        for m in range(1, n):
            ax.plot(x, y[:, m], color=plotting.MUTED_SERIES, lw=0.9)
        ax.plot(x, y[:, 0], color=plotting.CORE, lw=2)
        handles = [
            Line2D([], [], color=plotting.CORE, lw=2, label="M0 (fundamental)"),
            Line2D([], [], color=plotting.MUTED_SERIES, lw=1, label="Other supermodes"),
        ]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, fontsize=8)

    def _export(self) -> None:
        if self.result is None:
            return
        name = filedialog.asksaveasfilename(
            parent=self, defaultextension=".csv", filetypes=[("CSV", "*.csv")]
        )
        if not name:
            return
        y = self.result.output(self.output.get())
        columns = [self.result.values] + ([y] if y.ndim == 1 else list(y.T))
        names = ["M" + str(m) for m in range(y.shape[1])] if y.ndim == 2 else [self.output.get()]
        header = ",".join([self.parameter.get()] + names)
        np.savetxt(
            name, np.column_stack(columns), delimiter=",", header=header, comments="", fmt="%.10g"
        )
