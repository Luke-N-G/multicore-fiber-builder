"""Propagation: choose the launched light, then watch power move between cores.

Left (scrolls if needed): launch condition (per core or per supermode, amplitude
+ phase), propagation length, signal (continuous wave or pulse) and the optional
Kerr nonlinearity. Rarely changed pulse settings sit in a folded "Advanced"
section. Right: power (or pulse energy) versus z as curves or a heatmap, or the
pulse shapes at the current z; the cross-section at the current z (circles or,
in geometry mode, the real field); playback controls.

All settings are stored in the design (FiberDesign.analysis["propagation"]), so
saving the design keeps them.
"""

from __future__ import annotations

import time
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox, blended_transform_factory

from .. import physics, plotting, pulses
from . import theme
from .analysis import AnalysisWindow
from .panels import format_length
from .widgets import (
    Collapsible,
    FigurePanel,
    NumberField,
    ScrollableFrame,
    Tooltip,
    positive,
    set_enabled,
)
from .worker import Worker

SPEEDS = {"¼×": 0.25, "½×": 0.5, "1×": 1.0, "2×": 2.0, "4×": 4.0}
FPS = 30
SWEEP_SECONDS = 8  # one full sweep at 1× speed
MAX_COLOURED = len(plotting.SERIES)
LOG_FLOOR_DB = -40  # lowest power shown on the logarithmic heatmap scale
MAX_STORED_PULSE_VALUES = 25_000_000  # z samples × cores × time samples kept in memory
FIELD_PIXELS = 160
QUICK_KERR_STEPS = 20_000  # Kerr CW runs with fewer split steps run without a thread

# Per-length coefficients are entered per kilometre in geometry mode (the usual
# fibre units) and per length unit in topology mode; the solver needs them per
# unit of z (metres in geometry mode).
GAMMA_UNIT = {"geometry": "1/(W·km)", "topology": "1/(W·z)"}
BETA2_UNIT = {"geometry": "ps²/km", "topology": "ps²/z"}
PER_KM_TO_PER_Z = {"geometry": 1e-3, "topology": 1.0}
DEFAULTS = {
    "gamma": {"geometry": 1.3, "topology": 1.0},
    "beta2": {"geometry": -21.7, "topology": -1.0},
    "samples": {"cw": 600, "pulse": 120},
}


def lane_gap(n_cores: int) -> float:
    """Blank space between heatmap lanes, as a fraction of a row (none when rows get thin)."""
    if n_cores <= 60:
        return 0.3
    return 0.15 if n_cores <= 150 else 0.0


class PropagationWindow(AnalysisWindow):
    settings_key = "propagation"

    def __init__(self, app):
        super().__init__(app, "Propagation", "1320x780")
        s = self.saved_settings()
        self.basis = tk.StringVar(self, s.get("basis", "cores"))
        self.signal = tk.StringVar(self, s.get("signal", "cw"))
        self.normalise = tk.BooleanVar(self, s.get("normalise", True))
        self.nonlinear = tk.BooleanVar(self, s.get("nonlinear", False))
        self.coupling_dispersion = tk.BooleanVar(self, s.get("coupling_dispersion", True))
        self.auto_window = tk.BooleanVar(self, s.get("auto_window", True))
        self.view = tk.StringVar(self, s.get("view", "curves"))
        self.cross_view = tk.StringVar(self, s.get("cross_view", "circles"))
        self.log_scale = tk.BooleanVar(self, s.get("log_scale", False))
        self.shape = tk.StringVar(self, s.get("shape", "Gaussian"))
        self.speed = tk.StringVar(self, "1×")
        self.length = s.get("length", 1.0)
        self.auto_length = s.get("auto_length", True)
        self.samples = {**DEFAULTS["samples"], **s.get("samples", {})}
        self.power_w = s.get("power", 1.0)
        self.gamma = {**DEFAULTS["gamma"], **s.get("gamma", {})}
        self.beta2 = {**DEFAULTS["beta2"], **s.get("beta2", {})}
        self.fwhm = s.get("fwhm", 1.0)
        self.window_ps = s.get("window", 20.0)
        self.time_samples = s.get("time_samples", 1024)
        self._saved_launch = s.get("launch")

        self.n = 0
        self.launch: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # basis -> (amp, phase °)
        self.highlight: list[int] = [0]
        self.frame = 0
        self.result_kind = "cw"
        self._play_job = None
        self._run_job = None
        self._moving_slider = False
        self._background = None  # cached figure without the animated artists
        self._shown_regions: list = []  # screen regions painted by the last frame
        self._play_position = 0.0  # fractional frame while playing
        self._play_clock = 0.0
        self._animated: list = []
        self._sampling = None  # field-picture sampling for the current design
        self.worker = Worker(self)
        # True while the shown result belongs to an earlier design (a new one is
        # being calculated): the plot is then left as it is, without interaction.
        self._outdated = True
        self._run_start = 0.0
        self._drawn_layout = None  # what the current artists show; see _layout()

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self._build_controls()
        self._build_plot()
        self.refresh()

    # ── Layout: left panel ───────────────────────────────────────────────────

    def _build_controls(self) -> None:
        panel = ScrollableFrame(self, width=320, padding=(14, 12))
        panel.grid(row=0, column=0, sticky="ns")
        side = panel.content
        side.columnconfigure(1, weight=1)
        report = self.app.flash_error

        self._section(side, 0, "Launch condition")
        basis = ttk.Frame(side)
        basis.grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 6))
        for value, text in (("cores", "Per core"), ("modes", "Per supermode")):
            ttk.Radiobutton(
                basis,
                text=text,
                value=value,
                variable=self.basis,
                style=theme.TOGGLE,
                command=self._on_basis_change,
            ).pack(side="left", padx=1)

        self.table = ttk.Treeview(
            side,
            columns=("item", "beta", "amp", "phase"),
            show="headings",
            height=8,
            selectmode="extended",
        )
        for column, text, width in (
            ("item", "", 70),
            ("beta", "β", 80),
            ("amp", "Amplitude", 80),
            ("phase", "Phase °", 64),
        ):
            self.table.heading(column, text=text)
            self.table.column(
                column, width=width, anchor="e" if column != "item" else "w", stretch=False
            )
        self.table.grid(row=2, column=0, columnspan=2, sticky="nsew")
        table_scroll = ttk.Scrollbar(side, orient="vertical", command=self.table.yview)
        table_scroll.grid(row=2, column=2, sticky="ns")
        self.table.configure(yscrollcommand=table_scroll.set)
        self.table.bind("<<TreeviewSelect>>", lambda e: self._on_table_select())

        edit = ttk.Frame(side)
        edit.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        edit.columnconfigure(1, weight=1)
        self.amp_field = NumberField(
            edit,
            0,
            "Amplitude",
            "",
            on_commit=self._set_amplitude,
            check=lambda v: None if v >= 0 else "Use a phase for signs.",
            report=report,
        )
        self.phase_field = NumberField(edit, 1, "Phase", "°", on_commit=self._set_phase)
        ttk.Label(
            edit,
            text="Applies to all selected rows (Ctrl/Shift-click to select several). "
            "Selected cores, or cores clicked in the plot, are highlighted.",
            style="Muted.TLabel",
            justify="left",
            wraplength=270,
        ).grid(row=2, column=0, columnspan=3, sticky="w")
        presets = ttk.Frame(side)
        presets.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        for text, command in (
            ("Only selected", self._only_selected),
            ("All equal", self._all_equal),
            ("Clear", self._clear),
        ):
            ttk.Button(presets, text=text, command=command).pack(side="left", padx=(0, 4))

        self._separator(side, 5)
        self._section(side, 6, "Propagation")
        settings = self._grid_frame(side, 7)
        self.length_field = NumberField(
            settings, 0, "Length", "", on_commit=self._set_length, check=positive, report=report
        )
        ttk.Button(settings, text="Auto", width=5, command=self._auto_length).grid(
            row=0, column=3, padx=(4, 0)
        )
        self.samples_field = NumberField(
            settings,
            1,
            "Samples",
            "",
            on_commit=self._set_samples,
            fmt="{:.0f}",
            check=lambda v: None if 10 <= v <= 20000 and v == int(v) else "Use 10–20000 samples.",
            report=report,
        )
        self.normalise_check = ttk.Checkbutton(
            settings,
            text="Normalise input power to 1",
            variable=self.normalise,
            command=self.schedule_run,
        )
        self.normalise_check.grid(row=2, column=0, columnspan=4, sticky="w", pady=(4, 0))

        self._separator(side, 8)
        self._section(side, 9, "Signal")
        signal = ttk.Frame(side)
        signal.grid(row=10, column=0, columnspan=3, sticky="w", pady=(6, 4))
        for value, text in (("cw", "Continuous"), ("pulse", "Pulse")):
            ttk.Radiobutton(
                signal,
                text=text,
                value=value,
                variable=self.signal,
                style=theme.TOGGLE,
                command=self._on_signal_change,
            ).pack(side="left", padx=1)
        power = self._grid_frame(side, 11)
        self.power_field = NumberField(
            power, 0, "Input power", "W", on_commit=self._set_power, check=positive, report=report
        )
        self.pulse_box = self._grid_frame(side, 12)
        ttk.Label(self.pulse_box, text="Shape").grid(row=0, column=0, sticky="w", pady=2)
        shape = ttk.Combobox(
            self.pulse_box,
            textvariable=self.shape,
            values=pulses.PULSE_SHAPES,
            state="readonly",
            width=10,
        )
        shape.grid(row=0, column=1, sticky="ew", padx=(6, 4), pady=2)
        shape.bind("<<ComboboxSelected>>", lambda e: self.schedule_run())
        self.fwhm_field = NumberField(
            self.pulse_box,
            1,
            "Duration",
            "ps FWHM",
            on_commit=self._set_fwhm,
            check=positive,
            report=report,
        )
        self.beta2_field = NumberField(
            self.pulse_box, 2, "β2 (GVD)", "", on_commit=self._set_beta2, report=report
        )
        self.dispersion_check = ttk.Checkbutton(
            self.pulse_box,
            text="Coupling dispersion",
            variable=self.coupling_dispersion,
            command=self.schedule_run,
        )
        Tooltip(
            self.dispersion_check,
            "Include dC/dω from the geometry model: supermodes then travel at different "
            "group velocities, and non-identical cores have different group delays.",
        )
        self.dispersion_check.grid(row=3, column=0, columnspan=3, sticky="w", pady=(4, 0))
        advanced = Collapsible(self.pulse_box, "Advanced")
        advanced.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        advanced.body.columnconfigure(1, weight=1)
        ttk.Checkbutton(
            advanced.body,
            text="Choose time window automatically",
            variable=self.auto_window,
            command=self._on_auto_window,
        ).grid(row=0, column=0, columnspan=3, sticky="w")
        self.window_field = NumberField(
            advanced.body,
            1,
            "Time window",
            "ps",
            on_commit=self._set_window,
            check=positive,
            report=report,
        )
        self.time_samples_field = NumberField(
            advanced.body,
            2,
            "Time samples",
            "",
            on_commit=self._set_time_samples,
            fmt="{:.0f}",
            check=lambda v: None if 64 <= v <= 16384 and v == int(v) else "Use 64–16384.",
            report=report,
        )
        self.pulse_note = ttk.Label(self.pulse_box, style="Muted.TLabel", wraplength=270)
        self.pulse_note.grid(row=5, column=0, columnspan=3, sticky="w", pady=(4, 0))

        self._separator(side, 13)
        self._section(side, 14, "Kerr nonlinearity")
        kerr = self._grid_frame(side, 15)
        ttk.Checkbutton(
            kerr,
            text="Self-phase γ|A|² z in every core",
            variable=self.nonlinear,
            command=self._on_nonlinear_toggle,
        ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(2, 2))
        self.gamma_field = NumberField(
            kerr,
            1,
            "γ",
            "",
            on_commit=self._set_gamma,
            check=lambda v: None if v >= 0 else "γ cannot be negative.",
            report=report,
        )
        self.nonlinear_info = ttk.Label(kerr, style="Muted.TLabel", justify="left", wraplength=270)
        self.nonlinear_info.grid(row=2, column=0, columnspan=4, sticky="w")

        self._separator(side, 16)
        files = ttk.Frame(side)
        files.grid(row=17, column=0, columnspan=3, sticky="w")
        ttk.Button(
            files, text="Save figure…", command=lambda: self.save_figure(self.plot.figure)
        ).pack(side="left")
        ttk.Button(files, text="Export CSV…", command=self._export_csv).pack(side="left", padx=6)

    @staticmethod
    def _section(parent, row: int, title: str) -> None:
        ttk.Label(parent, text=title, style="Section.TLabel").grid(
            row=row, column=0, columnspan=3, sticky="w"
        )

    @staticmethod
    def _separator(parent, row: int) -> None:
        ttk.Separator(parent).grid(row=row, column=0, columnspan=3, sticky="ew", pady=12)

    @staticmethod
    def _grid_frame(parent, row: int) -> ttk.Frame:
        frame = ttk.Frame(parent)
        frame.grid(row=row, column=0, columnspan=3, sticky="ew")
        frame.columnconfigure(1, weight=1)
        return frame

    # ── Layout: plots ────────────────────────────────────────────────────────

    def _build_plot(self) -> None:
        right = ttk.Frame(self, padding=(0, 8, 12, 8))
        right.grid(row=0, column=1, sticky="nsew")
        self.plot = FigurePanel(right, figsize=(8, 5))
        self.plot.pack(fill="both", expand=True)
        self.plot.canvas.mpl_connect("button_press_event", self._on_plot_click)
        self.plot.canvas.mpl_connect("draw_event", self._on_full_draw)
        self.plot.canvas.mpl_connect("resize_event", self._on_resize)

        view = ttk.Frame(right, padding=(0, 0, 0, 6))
        view.pack(fill="x", side="top", before=self.plot)
        ttk.Label(view, text="Show").pack(side="left", padx=(0, 6))
        self.view_buttons = {}
        for value, text in (("curves", "Curves"), ("heatmap", "Heatmap"), ("pulses", "Pulses")):
            button = ttk.Radiobutton(
                view,
                text=text,
                value=value,
                variable=self.view,
                style=theme.TOGGLE,
                command=self._on_view_change,
            )
            button.pack(side="left", padx=1)
            self.view_buttons[value] = button
        self.log_check = ttk.Checkbutton(
            view, text="Log colour scale (dB)", variable=self.log_scale, command=self._redraw
        )
        self.log_check.pack(side="left", padx=(12, 0))
        # Real field pictures need physical cores: only offered in geometry mode.
        self.cross_bar = ttk.Frame(view)
        ttk.Label(self.cross_bar, text="Cross-section").pack(side="left", padx=(0, 6))
        for value, text in (("circles", "Circles"), ("field", "Field")):
            ttk.Radiobutton(
                self.cross_bar,
                text=text,
                value=value,
                variable=self.cross_view,
                style=theme.TOGGLE,
                command=self._redraw,
            ).pack(side="left", padx=1)

        self.live_note(right).pack(side="bottom", anchor="e", pady=(6, 0), before=self.plot)
        bar = ttk.Frame(right, padding=(0, 6, 0, 0))
        bar.pack(fill="x", side="bottom", before=self.plot)
        self.play_button = ttk.Button(
            bar, text="▶  Play", style=theme.ACCENT, command=self.toggle_play
        )
        self.play_button.pack(side="left")
        # "Cancel" while a long calculation runs; "Calculate" after cancelling.
        self.action_button = ttk.Button(bar, width=10)
        self.slider = ttk.Scale(bar, from_=0, to=1, command=self._on_slider)
        self.slider.pack(side="left", fill="x", expand=True, padx=10)
        self.z_label = ttk.Label(bar, width=16)
        self.z_label.pack(side="left")
        ttk.Label(bar, text="Speed").pack(side="left", padx=(10, 4))
        ttk.Combobox(
            bar, textvariable=self.speed, values=list(SPEEDS), width=4, state="readonly"
        ).pack(side="left")
        self.bind("<space>", lambda e: self.toggle_play())

    # ── Units and derived settings ───────────────────────────────────────────

    @property
    def mode_key(self) -> str:
        return "geometry" if self.physical_units else "topology"

    @property
    def unit(self) -> str:
        return "m" if self.physical_units else ""

    @property
    def is_pulse(self) -> bool:
        return self.signal.get() == "pulse"

    @property
    def gamma_per_z(self) -> float:
        """γ in 1/(W · unit of z), as the solver needs it."""
        return self.gamma[self.mode_key] * PER_KM_TO_PER_Z[self.mode_key]

    @property
    def beta2_per_z(self) -> float:
        return self.beta2[self.mode_key] * PER_KM_TO_PER_Z[self.mode_key]

    @property
    def show_fields(self) -> bool:
        return self.physical_units and self.cross_view.get() == "field"

    @property
    def power_label(self) -> str:
        if self.result_kind == "pulse":
            return "Pulse energy (pJ)"
        if self.nonlinear.get():
            return "Power (W)"
        return "Power (fraction of input)" if self.normalise.get() else "Power"

    @property
    def z_label_text(self) -> str:
        return f"z ({self.unit})" if self.unit else "z"

    def _store(self) -> None:
        """Save every setting in the design (kept when the design is saved)."""
        launch = {b: [a.tolist(), p.tolist()] for b, (a, p) in self.launch.items()}
        self.save_settings(
            {
                "basis": self.basis.get(),
                "launch": launch,
                "length": self.length,
                "auto_length": self.auto_length,
                "samples": dict(self.samples),
                "normalise": self.normalise.get(),
                "signal": self.signal.get(),
                "power": self.power_w,
                "shape": self.shape.get(),
                "fwhm": self.fwhm,
                "beta2": dict(self.beta2),
                "coupling_dispersion": self.coupling_dispersion.get(),
                "auto_window": self.auto_window.get(),
                "window": self.window_ps,
                "time_samples": self.time_samples,
                "nonlinear": self.nonlinear.get(),
                "gamma": dict(self.gamma),
                "view": self.view.get(),
                "cross_view": self.cross_view.get(),
                "log_scale": self.log_scale.get(),
            }
        )

    # ── Data ─────────────────────────────────────────────────────────────────

    def refresh(self) -> None:
        """Recompute from the current design (keeps the launch if the core count is unchanged)."""
        self.C = self.app.matrix().copy()
        self.modes = physics.supermodes(self.C)
        self.xy = self.design.positions()
        self.pairs = self.app.display_pairs()
        self._sampling = None
        n = len(self.C)
        if n != self.n:
            self.n = n
            self._reset_launch()
        if self.auto_length:
            self.length = physics.suggested_length(self.C)
        self._outdated = True
        self._update_controls()
        self._fill_table()
        self.run()

    def _reset_launch(self) -> None:
        """Launch from the saved settings if they fit this design, else into core / mode 0."""
        saved, self._saved_launch = self._saved_launch, None
        for basis in ("cores", "modes"):
            amp, phase = np.zeros(self.n), np.zeros(self.n)
            amp[0] = 1.0
            if saved and basis in saved and len(saved[basis][0]) == self.n:
                amp, phase = np.array(saved[basis][0], float), np.array(saved[basis][1], float)
            self.launch[basis] = (amp, phase)
        self.highlight = [int(i) for i in np.flatnonzero(self.launch["cores"][0])[:8]] or [0]

    def launch_field(self) -> np.ndarray:
        """Launched core amplitudes; |a|² in watts when the power is set in W."""
        amp, phase = self.launch[self.basis.get()]
        coeffs = amp * np.exp(1j * np.deg2rad(phase))
        field = self.modes.vectors @ coeffs if self.basis.get() == "modes" else coeffs
        norm = np.linalg.norm(field)
        if norm > 0 and (self.nonlinear.get() or self.is_pulse):
            field = field * np.sqrt(self.power_w) / norm
        elif norm > 0 and self.normalise.get():
            field = field / norm
        return field

    def schedule_run(self) -> None:
        if self._run_job is None:
            self._run_job = self.after(80, self.run)

    def run(self) -> None:
        """Recalculate: quick cases at once, slow ones (pulses, long Kerr runs) in a thread."""
        self._run_job = None
        self._update_controls()
        if self._play_job is not None:
            self.toggle_play()
        self._run_start = time.perf_counter()
        if self.is_pulse:
            self._run_pulse()
        else:
            self._run_cw()

    def _calculate(self, calculation, finish) -> None:
        """Run `calculation(progress)` in the background, then `finish(result)`."""
        self.action_button.configure(text="Cancel", command=self.cancel_run)
        self.action_button.pack(side="left", padx=(8, 0), after=self.play_button)
        self.z_label.configure(text="Calculating…")
        self.worker.start(calculation, finish, on_progress=self._show_progress)

    def _show_progress(self, fraction: float) -> None:
        self.z_label.configure(text=f"Calculating… {100 * fraction:.0f}%")

    def cancel_run(self) -> None:
        self.worker.cancel()
        self.action_button.configure(text="Calculate", command=self.run)
        self.z_label.configure(text="Cancelled")
        if self._outdated:  # the plot shows an earlier design: clear it
            self._animated, self._drawn_layout = [], None
            self.plot.figure.clear()
            self.plot.figure.text(
                0.5,
                0.5,
                "Calculation cancelled. Press Calculate to run it.",
                ha="center",
                va="center",
                color=plotting.TEXT_SECONDARY,
            )
            self.plot.draw()

    def _finish_run(self) -> None:
        self._outdated = False
        self.action_button.pack_forget()
        elapsed = time.perf_counter() - self._run_start
        if elapsed > 1:
            self.app.flash(f"Propagation calculated in {elapsed:.1f} s.")
        self.frame = min(self.frame, len(self.z) - 1)
        self.slider.configure(to=len(self.z) - 1)
        self._store()
        self._redraw()

    def _run_cw(self) -> None:
        z = np.linspace(0, self.length, self.samples["cw"])
        a0 = self.launch_field()

        def finish(amplitudes):
            self.result_kind, self.z = "cw", z
            self.amplitudes, self.power = amplitudes, np.abs(amplitudes) ** 2
            self._finish_run()

        if not self.nonlinear.get():
            self.worker.cancel()
            finish(physics.propagate(self.C, a0, z))
            return
        dz = z[1] - z[0] if len(z) > 1 else 0.0
        substeps = physics.nonlinear_substeps(self.C, self.gamma_per_z, self.power_w, dz, z[-1])
        affordable = max(1, physics.MAX_NONLINEAR_STEPS // max(len(z) - 1, 1))
        if substeps > affordable:
            substeps = affordable
            self.app.flash_error(
                "Very strong nonlinearity for this length: results may be inaccurate. "
                "Shorten the length or lower the power."
            )
        C, gamma = self.C.copy(), self.gamma_per_z

        def calculation(progress=None):
            return physics.propagate_nonlinear(C, a0, z, gamma, substeps, progress)

        if substeps * (len(z) - 1) * max(1, self.n / 20) ** 2 <= QUICK_KERR_STEPS:
            self.worker.cancel()
            finish(calculation())
        else:
            self._calculate(calculation, finish)

    def _run_pulse(self) -> None:
        C1 = (
            physics.coupling_dispersion(self.design)
            if self.coupling_dispersion.get() and self.physical_units
            else np.zeros_like(self.C)
        )
        if self.auto_window.get():
            self.window_ps, self.time_samples = pulses.auto_time_grid(
                self.fwhm, self.beta2_per_z, self.length, C1
            )
        nt = self.time_samples
        nz = min(self.samples["pulse"], max(2, MAX_STORED_PULSE_VALUES // (self.n * nt)))
        if nz < self.samples["pulse"]:
            self.app.flash_error(f"Reduced to {nz} z samples to fit in memory.")
        t = pulses.time_axis(self.window_ps, nt)
        z = np.linspace(0, self.length, nz)
        a0 = self.launch_field()[:, None] * pulses.envelope(self.shape.get(), self.fwhm, t)
        gamma = self.gamma_per_z if self.nonlinear.get() else 0.0
        C, beta2 = self.C.copy(), self.beta2_per_z
        note = f"Time window {self.window_ps:.3g} ps, {nt} samples · peak power {self.power_w:g} W"

        def calculation(progress):
            return pulses.propagate_pulse(C, C1, beta2, gamma, a0, t, z, progress=progress)

        def finish(result):
            self.result_kind, self.z, self.t = "pulse", z, t
            self.pulse_power, self.coherence = result.power, result.coherence
            self.power = result.energy
            self.pulse_note.configure(
                text=f"{note} · energy {self.power[:, 0].sum():.3g} pJ · {result.steps} steps"
            )
            if result.capped:
                self.app.flash_error(
                    "Strong nonlinearity for this length: results may be inaccurate."
                )
            self._finish_run()

        self._calculate(calculation, finish)

    # ── Drawing ──────────────────────────────────────────────────────────────

    def _line_colours(self) -> dict[int, str]:
        """Cores drawn in colour: all of them up to 8, otherwise the highlighted ones."""
        if self.n <= MAX_COLOURED:
            return {i: plotting.SERIES[i] for i in range(self.n)}
        return {i: plotting.SERIES[k] for k, i in enumerate(self.highlight[:MAX_COLOURED])}

    def _redraw(self) -> None:
        self._update_controls()
        self._store()
        self._draw()

    def _layout(self) -> tuple:
        """Everything that decides which artists exist; data and limits excluded."""
        return (
            self.view.get(),
            self.show_fields,
            self.result_kind,
            self.n,
            tuple(self._line_colours().items()),
            self.log_scale.get(),
            self.power_label,
            self.z_label_text,
            bool(self.power.any()),
        )

    def _draw(self) -> None:
        """Show the result: updates the existing artists when possible, else rebuilds."""
        if self._outdated:  # drawn when the calculation for this design finishes
            return
        layout = self._layout()
        # Field pictures depend on the core geometry (their sampling is reset when
        # the design changes): those are rebuilt.
        if layout == self._drawn_layout and not (self.show_fields and self._sampling is None):
            self._update_artists()
            return
        self._drawn_layout = layout
        self._build_artists()

    def _update_artists(self) -> None:
        view = self.view.get()
        if view == "heatmap":
            self._update_heatmap()
        elif view == "pulses":
            self._update_pulses()
        else:
            self._update_curves()
        if not self.show_fields:
            plotting.relocate(self.cross, self.ax_cross, self.xy, self.pairs)
        self._background = None
        self._show_frame()

    def _build_artists(self) -> None:
        fig = self.plot.figure
        fig.clear()
        view = self.view.get()
        top = 0.86 if view != "heatmap" else 0.93  # curves need room for a legend above
        space = 0.25 if view == "heatmap" or self.show_fields else 0.08
        grid = fig.add_gridspec(
            1, 2, width_ratios=[1.55, 1], left=0.07, right=0.98, top=top, bottom=0.11, wspace=space
        )
        self.ax_power = fig.add_subplot(grid[0])
        self.ax_cross = fig.add_subplot(grid[1])
        colours = self._line_colours()
        if view == "heatmap":
            self._draw_heatmap(colours)
        elif view == "pulses":
            self._draw_pulses(colours)
        else:
            self._draw_curves(colours)
        if not self.power.any():
            self.ax_power.text(
                0.5,
                0.5,
                "The launched field is zero.\nSet an amplitude on the left.",
                transform=self.ax_power.transAxes,
                ha="center",
                va="center",
                color=plotting.TEXT_SECONDARY,
            )
        self._draw_cross_section(colours)
        self.z_text = self.ax_cross.text(
            0.5, 1.03, "", transform=self.ax_cross.transAxes, ha="center", va="bottom", fontsize=10
        )
        # Only these change between frames; they are redrawn on top of a cached
        # background ("blitting"), which keeps playback smooth.
        self._animated = [*self._cross_artists, *self._left_artists, self.z_text]
        for artist in self._animated:
            artist.set_animated(True)
        self._background = None
        self._show_frame()
        self.plot.draw()

    def _draw_curves(self, colours: dict[int, str]) -> None:
        """One line per core versus z; uncoloured cores in grey."""
        ax = self.ax_power
        peak = max(self.power.max(), 1e-300)
        muted = [
            np.column_stack([self.z, self.power[i]]) for i in range(self.n) if i not in colours
        ]
        self.curve_muted = None
        if muted:
            self.curve_muted = LineCollection(
                muted, colors=plotting.MUTED_SERIES, linewidths=0.8, zorder=1
            )
            ax.add_collection(self.curve_muted)
        self.curve_lines = {}
        for i, colour in colours.items():
            (self.curve_lines[i],) = ax.plot(
                self.z, self.power[i], color=colour, lw=1.8, label=f"Core {i}"
            )
        handles = list(self.curve_lines.values())
        ax.set_xlim(0, self.length)
        ax.set_ylim(0, 1.05 * peak if self.power.any() else 1)
        ax.set_xlabel(self.z_label_text)
        ax.set_ylabel(self.power_label)
        ax.grid(axis="y")
        self._legend(ax, handles, bool(muted))
        self.cursor = ax.axvline(0, color=plotting.TEXT, lw=1, ls=(0, (4, 3)), zorder=3)
        self._left_artists = [self.cursor]

    def _update_curves(self) -> None:
        for i, line in self.curve_lines.items():
            line.set_data(self.z, self.power[i])
        if self.curve_muted is not None:
            self.curve_muted.set_segments(
                [
                    np.column_stack([self.z, self.power[i]])
                    for i in range(self.n)
                    if i not in self.curve_lines
                ]
            )
        peak = max(self.power.max(), 1e-300)
        self.ax_power.set_xlim(0, self.length)
        self.ax_power.set_ylim(0, 1.05 * peak if self.power.any() else 1)

    def _legend(self, ax, handles: list, muted: bool) -> None:
        if muted:
            handles = handles + [
                Line2D([], [], color=plotting.MUTED_SERIES, lw=1, label="Other cores")
            ]
        if handles:
            ax.legend(
                handles=handles,
                loc="lower left",
                bbox_to_anchor=(0, 1.01),
                ncols=min(len(handles), 5),
                fontsize=8,
                handlelength=1.5,
            )

    def _draw_heatmap(self, colours: dict[int, str]) -> None:
        """One lane per core along z, coloured by power (linear or in dB below the peak).

        Blank gaps between the lanes make clear that each row is a separate core,
        not a continuous field.
        """
        ax = self.ax_power
        data, limits, label = self._heatmap_data()
        self.heat_image = image = ax.imshow(
            data,
            aspect="auto",
            origin="upper",
            extent=(0, self.length, self.n - 0.5, -0.5),
            cmap=plotting.POWER_CMAP,
            vmin=limits[0],
            vmax=limits[1],
            interpolation="nearest",  # never blend neighbouring lanes (see _heatmap_data)
        )
        gap = lane_gap(self.n)
        self.heat_gaps = []
        if gap and self.n > 1:
            self.heat_gaps = ax.barh(
                np.arange(self.n - 1) + 0.5,
                self.length,
                height=gap,
                color=plotting.SURFACE,
                linewidth=0,
                zorder=2,
            )
        ax.set_ylim(*self._heatmap_ylim())
        bar = self.plot.figure.colorbar(image, ax=ax, pad=0.015, fraction=0.04)
        bar.set_label(label)
        bar.outline.set_visible(False)
        ax.set_xlabel(self.z_label_text)
        ax.set_ylabel("Core")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=min(self.n, 30), integer=True))
        for spine in ax.spines.values():
            spine.set_visible(False)
        # Coloured squares left of the rows link highlighted cores to the cross-section.
        if colours and self.n > 1:
            ax.scatter(
                np.full(len(colours), -0.012),
                list(colours),
                c=list(colours.values()),
                marker="s",
                s=22,
                transform=blended_transform_factory(ax.transAxes, ax.transData),
                clip_on=False,
                zorder=4,
            )
        self.cursor = ax.axvline(0, color=plotting.SELECTION, lw=1.5, zorder=3)
        self._left_artists = [self.cursor]

    def _heatmap_data(self):
        """(image data, colour limits, colour bar label) for the heatmap.

        The image is shown with nearest-neighbour pixels so each lane shows only
        its own core (smoothing filters would blend in the neighbouring lanes,
        which a log scale makes visible). When there are more z samples than
        pixels, the power is averaged over z here instead, lane by lane.
        """
        power = self.power
        columns = max(int(self.ax_power.bbox.width), 1)
        if power.shape[1] > columns:
            edges = np.linspace(0, power.shape[1], columns + 1).astype(int)
            power = np.add.reduceat(power, edges[:-1], axis=1) / np.diff(edges)
        peak = max(self.power.max(), 1e-300)
        if self.log_scale.get():
            data = 10 * np.log10(np.maximum(power / peak, 10 ** (LOG_FLOOR_DB / 10)))
            return data, (LOG_FLOOR_DB, 0), "dB below peak"
        return power, (0, peak), self.power_label

    def _heatmap_ylim(self) -> tuple[float, float]:
        """Trim the outer lanes by half a gap so every lane has the same height."""
        half_gap = lane_gap(self.n) / 2 if self.n > 1 else 0.0
        return self.n - 0.5 - half_gap, -0.5 + half_gap

    def _on_resize(self, _event) -> None:
        """The cached background has the old size, and the heatmap is binned per pixel."""
        self._background = None
        if self.view.get() == "heatmap" and not self._outdated and self._animated:
            self.heat_image.set_data(self._heatmap_data()[0])

    def _update_heatmap(self) -> None:
        data, limits, _ = self._heatmap_data()
        self.heat_image.set_data(data)
        self.heat_image.set_extent((0, self.length, self.n - 0.5, -0.5))
        self.heat_image.set_clim(*limits)
        for bar in self.heat_gaps:
            bar.set_width(self.length)
        self.ax_power.set_xlim(0, self.length)
        self.ax_power.set_ylim(*self._heatmap_ylim())

    def _draw_pulses(self, colours: dict[int, str]) -> None:
        """Power versus time in every core at the current z (pulse mode)."""
        ax = self.ax_power
        t, p = self.t, self.pulse_power
        self._pulse_limits()
        ax.set_xlabel("Time (ps)")
        ax.set_ylabel("Power (W)")
        ax.grid(axis="y")
        others = [i for i in range(self.n) if i not in colours]
        self.pulse_muted = LineCollection([], colors=plotting.MUTED_SERIES, linewidths=0.8)
        self.pulse_muted_cores = others
        ax.add_collection(self.pulse_muted)
        self.pulse_lines = {}
        for i, colour in colours.items():
            (self.pulse_lines[i],) = ax.plot(t, p[0, i], color=colour, lw=1.8, label=f"Core {i}")
        self._legend(ax, list(self.pulse_lines.values()), bool(others))
        self._left_artists = [self.pulse_muted, *self.pulse_lines.values()]

    def _pulse_limits(self) -> None:
        """Time range where there is light, at any z."""
        t, p = self.t, self.pulse_power
        total = p.sum(axis=1).max(axis=0)
        inside = np.flatnonzero(total > 1e-3 * max(total.max(), 1e-300))
        t0, t1 = (t[inside[0]], t[inside[-1]]) if inside.size else (t[0], t[-1])
        margin = 0.05 * (t1 - t0 or 1.0)
        self.ax_power.set_xlim(t0 - margin, t1 + margin)
        self.ax_power.set_ylim(0, 1.05 * max(float(p.max()), 1e-300))

    def _update_pulses(self) -> None:
        for line in self.pulse_lines.values():
            line.set_xdata(self.t)  # y data is set per frame
        self._pulse_limits()

    def _draw_cross_section(self, colours: dict[int, str]) -> None:
        if self.show_fields:
            if self._sampling is None:
                self._sampling = plotting.field_sampling(self.design, FIELD_PIXELS)
            self.cross_picture = plotting.draw_field_picture(
                self.ax_cross,
                self.design,
                self._field_values(0),
                signed=False,
                sampling=self._sampling,
            )
            bar = self.plot.figure.colorbar(
                self.cross_picture.image, ax=self.ax_cross, shrink=0.55, pad=0.02, location="bottom"
            )
            bar.set_label("Intensity / peak at this z")
            self._cross_artists = [self.cross_picture.image, *self.cross_picture.labels]
        else:
            outline = [colours.get(i, plotting.TEXT_SECONDARY) for i in range(self.n)]
            peak = max(self.power.max(), 1e-300)
            self.cross = plotting.draw_power(
                self.ax_cross, self.xy, self.pairs, self.power[:, 0] / peak, outline=outline
            )
            bar = self.plot.figure.colorbar(
                self.cross.cores, ax=self.ax_cross, shrink=0.55, pad=0.02, location="bottom"
            )
            bar.set_label("Energy / peak" if self.result_kind == "pulse" else "Power / peak")
            self._cross_artists = [self.cross.cores, *self.cross.labels]
        bar.outline.set_visible(False)

    def _field_values(self, frame: int):
        """Core amplitudes (CW) or the time-integrated coherence matrix (pulse)."""
        if self.result_kind == "pulse":
            return self.coherence[frame]
        return self.amplitudes[:, frame]

    def _show_frame(self) -> None:
        if self._outdated or not self._animated:
            return
        i = self.frame
        if self.show_fields:
            plotting.update_field_picture(self.cross_picture, self._field_values(i))
        else:
            plotting.update_power(self.cross, self.power[:, i] / max(self.power.max(), 1e-300))
        if self.view.get() == "pulses":
            for core, line in self.pulse_lines.items():
                line.set_ydata(self.pulse_power[i, core])
            self.pulse_muted.set_segments(
                [np.column_stack([self.t, self.pulse_power[i, c]]) for c in self.pulse_muted_cores]
            )
        else:
            self.cursor.set_xdata([self.z[i], self.z[i]])
        text = f"z = {self.z[i]:.4g} {self.unit}".strip()
        self.z_text.set_text(text)
        self.z_label.configure(text=text)
        self._moving_slider = True
        self.slider.set(i)
        self._moving_slider = False
        self._blit()

    def _on_full_draw(self, _event) -> None:
        """After a normal redraw: remember the background, then paint the frame."""
        canvas = self.plot.canvas
        self._background = canvas.copy_from_bbox(self.plot.figure.bbox)
        for artist in self._animated:
            self.plot.figure.draw_artist(artist)
        canvas.blit(self.plot.figure.bbox)
        # The next frame must also erase what this one painted (e.g. the cursor).
        self._shown_regions = self._changed_regions() if self._animated else []

    def _blit(self) -> None:
        """Paint the animated artists over the cached background.

        Only the regions that change are sent to the screen (the cursor strips,
        the cross-section and the z label): copying the whole figure to the
        window is what makes playback slow in large or full-screen windows.
        """
        canvas = self.plot.canvas
        if self._background is None:
            self.plot.draw()
            return
        canvas.restore_region(self._background)
        for artist in self._animated:
            self.plot.figure.draw_artist(artist)
        regions = self._changed_regions()
        # Each region also covers what the previous frame painted there (an old
        # cursor or z label must be erased); few, larger blits are faster than many.
        for k, region in enumerate(regions):
            if k < len(self._shown_regions):
                region = Bbox.union([region, self._shown_regions[k]])
            canvas.blit(region)
        self._shown_regions = regions

    def _changed_regions(self) -> list:
        """Screen boxes whose content changes between frames, in a fixed order."""
        renderer = self.plot.canvas.get_renderer()
        cross = Bbox.union([self.ax_cross.bbox, self.z_text.get_window_extent(renderer)])
        if self.view.get() == "pulses":
            left = self.ax_power.bbox
        else:  # only the z cursor moves on the left
            left = self.cursor.get_window_extent(renderer).padded(4)
        figure_box = self.plot.figure.bbox
        regions = []
        for box in (cross, left):
            box = Bbox.intersection(box.padded(2), figure_box)
            regions.append(box if box is not None else Bbox.from_bounds(0, 0, 0, 0))
        return regions

    # ── Controls that depend on the settings ─────────────────────────────────

    def _update_controls(self) -> None:
        """Show only the options that apply, with the right labels and units."""
        pulse, nonlinear, mode = self.is_pulse, self.nonlinear.get(), self.mode_key
        self.length_field.set(self.length)
        self.length_field.unit_label.configure(text=self.unit)
        self.samples_field.set(self.samples[self.signal.get()])
        set_enabled(self.normalise_check, not (pulse or nonlinear))
        self.power_field.label.configure(text="Peak power" if pulse else "Input power")
        self.power_field.set(self.power_w)
        set_enabled(self.power_field.entry, pulse or nonlinear)
        if pulse:
            self.pulse_box.grid()
        else:
            self.pulse_box.grid_remove()
        self.fwhm_field.set(self.fwhm)
        self.beta2_field.set(self.beta2[mode])
        self.beta2_field.unit_label.configure(text=BETA2_UNIT[mode])
        set_enabled(self.dispersion_check, self.physical_units)
        self.window_field.set(self.window_ps)
        self.time_samples_field.set(self.time_samples)
        set_enabled(self.window_field.entry, not self.auto_window.get())
        set_enabled(self.time_samples_field.entry, not self.auto_window.get())
        self.gamma_field.set(self.gamma[mode])
        self.gamma_field.unit_label.configure(text=GAMMA_UNIT[mode])
        set_enabled(self.gamma_field.entry, nonlinear)
        self.nonlinear_info.configure(text=self._nonlinear_summary() if nonlinear else "")
        if pulse:
            self.view_buttons["pulses"].pack(
                side="left", padx=1, after=self.view_buttons["heatmap"]
            )
        else:
            self.view_buttons["pulses"].pack_forget()
            if self.view.get() == "pulses":
                self.view.set("curves")
        set_enabled(self.log_check, self.view.get() == "heatmap")
        if self.physical_units:
            self.cross_bar.pack(side="right")
        else:
            self.cross_bar.pack_forget()

    def _nonlinear_summary(self) -> str:
        """Nonlinear length and P / P_crit, where P_crit = 4κ/γ switches a two-core coupler."""
        rate = self.gamma_per_z * self.power_w  # γP, per unit of z
        if rate <= 0:
            return "γ = 0: propagation is linear."
        length = 1 / rate
        text = "Nonlinear length 1/(γP): " + (
            format_length(length) if self.physical_units else f"{length:.3g}"
        )
        kappa = np.abs(self.C - np.diag(np.diag(self.C))).max() if self.n > 1 else 0.0
        if kappa > 0:
            text += f"\nγP / 4κmax = {rate / (4 * kappa):.3g}  (≈1: two-core switching power)"
        return text

    # ── Playback ─────────────────────────────────────────────────────────────

    def toggle_play(self) -> None:
        if self._play_job is None and (self._outdated or not self._animated):
            return
        if self._play_job is not None:
            self.after_cancel(self._play_job)
            self._play_job = None
            self.play_button.configure(text="▶  Play")
        else:
            if self.frame >= len(self.z) - 1:
                self.frame = 0
            self.play_button.configure(text="❚❚  Pause")
            self._play_position, self._play_clock = float(self.frame), time.perf_counter()
            self._tick()

    def _tick(self) -> None:
        """Advance by the time that has passed, so slow frames do not slow the playback."""
        start = time.perf_counter()
        n = len(self.z)
        frames_per_second = n * SPEEDS[self.speed.get()] / SWEEP_SECONDS
        self._play_position += (start - self._play_clock) * frames_per_second
        self._play_clock = start
        self._play_position %= n
        frame = int(self._play_position)
        if frame != self.frame:
            self.frame = frame
            self._show_frame()
        # Leave the event loop some idle time even if a frame was slow.
        elapsed_ms = 1000 * (time.perf_counter() - start)
        self._play_job = self.after(max(10, int(1000 / FPS - elapsed_ms)), self._tick)

    def _on_slider(self, value) -> None:
        frame = int(round(float(value)))
        if self._outdated or not self._animated:  # nothing (current) drawn yet
            return
        if not self._moving_slider and frame != self.frame:
            self.frame = frame
            self._show_frame()

    def close(self) -> None:
        self.worker.cancel()
        if self._play_job is not None:
            self.after_cancel(self._play_job)
        if self._run_job is not None:
            self.after_cancel(self._run_job)
        super().close()

    # ── Launch table ─────────────────────────────────────────────────────────

    def _fill_table(self) -> None:
        modes = self.basis.get() == "modes"
        amp, phase = self.launch[self.basis.get()]
        selected = self.table.selection()
        self.table.configure(
            displaycolumns=("item", "beta", "amp", "phase") if modes else ("item", "amp", "phase")
        )
        self.table.delete(*self.table.get_children())
        for k in range(self.n):
            beta = f"{self.modes.betas[k]:.4g}" if modes else ""
            self.table.insert(
                "",
                "end",
                iid=str(k),
                values=(
                    f"M{k}" if modes else f"Core {k}",
                    beta,
                    f"{amp[k]:.4g}",
                    f"{phase[k]:.4g}",
                ),
            )
        keep = [s for s in selected if int(s) < self.n] or ["0"]
        self.table.selection_set(keep)

    def _selected_rows(self) -> list[int]:
        return [int(s) for s in self.table.selection()]

    def _on_table_select(self) -> None:
        rows = self._selected_rows()
        if not rows:
            return
        amp, phase = self.launch[self.basis.get()]
        self.amp_field.set(amp[rows[0]], force=True)
        self.phase_field.set(phase[rows[0]], force=True)
        if self.basis.get() == "cores" and rows[:MAX_COLOURED] != self.highlight:
            self.highlight = rows[:MAX_COLOURED]
            if self.n > MAX_COLOURED:
                self._draw()

    def _edit_launch(self, change) -> None:
        amp, phase = self.launch[self.basis.get()]
        change(amp, phase, self._selected_rows())
        self._fill_table()
        self.schedule_run()

    def _set_amplitude(self, value: float) -> None:
        def change(amp, phase, rows):
            amp[rows] = value

        self._edit_launch(change)

    def _set_phase(self, value: float) -> None:
        def change(amp, phase, rows):
            phase[rows] = value

        self._edit_launch(change)

    def _only_selected(self) -> None:
        def change(amp, phase, rows):
            amp[:] = 0
            amp[rows] = 1
            phase[:] = 0

        self._edit_launch(change)

    def _all_equal(self) -> None:
        def change(amp, phase, rows):
            amp[:] = 1
            phase[:] = 0

        self._edit_launch(change)

    def _clear(self) -> None:
        def change(amp, phase, rows):
            amp[:] = 0

        self._edit_launch(change)

    def _on_basis_change(self) -> None:
        self._fill_table()
        self._on_table_select()
        self.schedule_run()

    # ── Setting changes ──────────────────────────────────────────────────────

    def _on_view_change(self) -> None:
        self._redraw()

    def _on_signal_change(self) -> None:
        self.frame = 0
        self.schedule_run()

    def _on_nonlinear_toggle(self) -> None:
        self.schedule_run()

    def _on_auto_window(self) -> None:
        self._update_controls()
        self.schedule_run()

    def _set_length(self, value: float) -> None:
        self.length, self.auto_length = value, False
        self.schedule_run()

    def _auto_length(self) -> None:
        self.auto_length = True
        self.length = physics.suggested_length(self.C)
        self.length_field.set(self.length, force=True)
        self.schedule_run()

    def _set_samples(self, value: float) -> None:
        self.samples[self.signal.get()] = int(value)
        self.schedule_run()

    def _set_power(self, value: float) -> None:
        self.power_w = value
        self.schedule_run()

    def _set_gamma(self, value: float) -> None:
        self.gamma[self.mode_key] = value
        self.schedule_run()

    def _set_beta2(self, value: float) -> None:
        self.beta2[self.mode_key] = value
        self.schedule_run()

    def _set_fwhm(self, value: float) -> None:
        self.fwhm = value
        self.schedule_run()

    def _set_window(self, value: float) -> None:
        self.window_ps = value
        self.schedule_run()

    def _set_time_samples(self, value: float) -> None:
        self.time_samples = int(value)
        self.schedule_run()

    def _on_plot_click(self, event) -> None:
        """Clicking a core in the cross-section selects / highlights it."""
        if self._outdated or event.inaxes is not getattr(self, "ax_cross", None) or self.n == 0:
            return
        d = np.hypot(self.xy[:, 0] - event.xdata, self.xy[:, 1] - event.ydata)
        core = int(np.argmin(d))
        if self.show_fields:
            reach = 1.5 * self.design.cores[core].radius_um
        else:
            reach = 1.2 * self.cross.max_radius
        if d[core] > reach:
            return
        if self.basis.get() == "cores":
            self.table.selection_set([str(core)])
            self.table.see(str(core))
        else:
            if core in self.highlight:
                self.highlight.remove(core)
            else:
                self.highlight = (self.highlight + [core])[-MAX_COLOURED:]
            self._draw()

    def _export_csv(self) -> None:
        if self._outdated:
            self.app.flash_error("Wait for the calculation to finish.")
            return
        name = filedialog.asksaveasfilename(
            parent=self, defaultextension=".csv", filetypes=[("CSV", "*.csv")]
        )
        if not name:
            return
        if self.view.get() == "pulses":  # pulse shapes at the current z
            columns = [self.t] + list(self.pulse_power[self.frame])
            header = ["t (ps)"] + [f"P{i} (W)" for i in range(self.n)]
        else:
            if self.result_kind == "pulse":
                unit = " (pJ)"
            else:
                unit = " (W)" if self.nonlinear.get() else ""
            columns = [self.z] + list(self.power)
            header = [self.z_label_text] + [f"P{i}{unit}" for i in range(self.n)]
        np.savetxt(
            name,
            np.column_stack(columns),
            delimiter=",",
            header=",".join(header),
            comments="",
            fmt="%.8g",
        )
