"""Propagation: choose the launched field, then watch power move between cores.

Left: launch condition (per core or per supermode, amplitude + phase) and the
propagation length. Right: power in every core versus z, the cross-section at
the current z, and playback controls.
"""

from __future__ import annotations

import time
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from .. import physics, plotting
from . import theme
from .analysis import AnalysisWindow
from .widgets import FigurePanel, NumberField, positive

SPEEDS = {"¼×": 0.25, "½×": 0.5, "1×": 1.0, "2×": 2.0, "4×": 4.0}
FPS = 30
SWEEP_SECONDS = 8  # one full sweep at 1× speed
MAX_COLOURED = len(plotting.SERIES)


class PropagationWindow(AnalysisWindow):
    def __init__(self, app):
        super().__init__(app, "Propagation", "1300x740")
        self.basis = tk.StringVar(self, "cores")
        self.normalise = tk.BooleanVar(self, True)
        self.speed = tk.StringVar(self, "1×")
        self.length = 1.0
        self.samples = 600
        self.auto_length = True
        self.n = 0
        self.launch: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # basis -> (amp, phase °)
        self.highlight: list[int] = [0]
        self.frame = 0
        self._play_job = None
        self._run_job = None
        self._moving_slider = False
        self._background = None  # cached figure without the animated artists
        self._animated: list = []

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self._build_controls()
        self._build_plot()
        self.refresh()

    # ── Layout ───────────────────────────────────────────────────────────────

    def _build_controls(self) -> None:
        side = ttk.Frame(self, padding=(14, 12))
        side.grid(row=0, column=0, sticky="ns")
        side.columnconfigure(1, weight=1)

        ttk.Label(side, text="Launch condition", style="Section.TLabel").grid(
            row=0, column=0, columnspan=3, sticky="w"
        )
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
            height=12,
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
        self.table.grid(row=2, column=0, columnspan=3, sticky="nsew")
        side.rowconfigure(2, weight=1)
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
            report=self.app.flash_error,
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

        ttk.Separator(side).grid(row=5, column=0, columnspan=3, sticky="ew", pady=12)
        ttk.Label(side, text="Propagation", style="Section.TLabel").grid(
            row=6, column=0, columnspan=3, sticky="w", pady=(0, 4)
        )
        settings = ttk.Frame(side)
        settings.grid(row=7, column=0, columnspan=3, sticky="ew")
        settings.columnconfigure(1, weight=1)
        self.length_field = NumberField(
            settings,
            0,
            "Length",
            "",
            on_commit=self._set_length,
            check=positive,
            report=self.app.flash_error,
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
            report=self.app.flash_error,
        )
        ttk.Checkbutton(
            settings,
            text="Normalise input power to 1",
            variable=self.normalise,
            command=self.schedule_run,
        ).grid(row=2, column=0, columnspan=4, sticky="w", pady=(4, 0))

        ttk.Separator(side).grid(row=8, column=0, columnspan=3, sticky="ew", pady=12)
        files = ttk.Frame(side)
        files.grid(row=9, column=0, columnspan=3, sticky="w")
        ttk.Button(
            files, text="Save figure…", command=lambda: self.save_figure(self.plot.figure)
        ).pack(side="left")
        ttk.Button(files, text="Export CSV…", command=self._export_csv).pack(side="left", padx=6)

    def _build_plot(self) -> None:
        right = ttk.Frame(self, padding=(0, 8, 12, 8))
        right.grid(row=0, column=1, sticky="nsew")
        self.plot = FigurePanel(right, figsize=(8, 5))
        self.plot.pack(fill="both", expand=True)
        self.plot.canvas.mpl_connect("button_press_event", self._on_plot_click)
        self.plot.canvas.mpl_connect("draw_event", self._on_full_draw)

        self.live_note(right).pack(side="bottom", anchor="e", pady=(6, 0), before=self.plot)
        bar = ttk.Frame(right, padding=(0, 6, 0, 0))
        bar.pack(fill="x", side="bottom", before=self.plot)
        self.play_button = ttk.Button(
            bar, text="▶  Play", style=theme.ACCENT, command=self.toggle_play
        )
        self.play_button.pack(side="left")
        self.slider = ttk.Scale(bar, from_=0, to=1, command=self._on_slider)
        self.slider.pack(side="left", fill="x", expand=True, padx=10)
        self.z_label = ttk.Label(bar, width=16)
        self.z_label.pack(side="left")
        ttk.Label(bar, text="Speed").pack(side="left", padx=(10, 4))
        ttk.Combobox(
            bar, textvariable=self.speed, values=list(SPEEDS), width=4, state="readonly"
        ).pack(side="left")
        self.bind("<space>", lambda e: self.toggle_play())

    # ── Data ─────────────────────────────────────────────────────────────────

    @property
    def unit(self) -> str:
        return "m" if self.physical_units else ""

    def refresh(self) -> None:
        """Recompute from the current design (keeps the launch if the core count is unchanged)."""
        self.C = self.app.matrix().copy()
        self.modes = physics.supermodes(self.C)
        self.xy = self.design.positions()
        self.pairs = self.app.display_pairs()
        n = len(self.C)
        if n != self.n:
            self.n = n
            for basis in ("cores", "modes"):
                amp = np.zeros(n)
                amp[0] = 1.0
                self.launch[basis] = (amp, np.zeros(n))
            self.highlight = [0]
        if self.auto_length:
            self.length = physics.suggested_length(self.C)
        self.length_field.set(self.length)
        self.length_field.unit_label.configure(text=self.unit)
        self.samples_field.set(self.samples)
        self._fill_table()
        self.run()

    def launch_field(self) -> np.ndarray:
        amp, phase = self.launch[self.basis.get()]
        coeffs = amp * np.exp(1j * np.deg2rad(phase))
        field = self.modes.vectors @ coeffs if self.basis.get() == "modes" else coeffs
        norm = np.linalg.norm(field)
        if self.normalise.get() and norm > 0:
            field = field / norm
        return field

    def schedule_run(self) -> None:
        if self._run_job is None:
            self._run_job = self.after(80, self.run)

    def run(self) -> None:
        self._run_job = None
        self.z = np.linspace(0, self.length, self.samples)
        self.power = np.abs(physics.propagate(self.C, self.launch_field(), self.z)) ** 2
        self.frame = min(self.frame, self.samples - 1)
        self.slider.configure(to=self.samples - 1)
        self._draw()

    # ── Drawing ──────────────────────────────────────────────────────────────

    def _line_colours(self) -> dict[int, str]:
        """Cores drawn in colour: all of them up to 8, otherwise the highlighted ones."""
        if self.n <= MAX_COLOURED:
            return {i: plotting.SERIES[i] for i in range(self.n)}
        return {i: plotting.SERIES[k] for k, i in enumerate(self.highlight[:MAX_COLOURED])}

    def _draw(self) -> None:
        fig = self.plot.figure
        fig.clear()
        grid = fig.add_gridspec(
            1, 2, width_ratios=[1.55, 1], left=0.07, right=0.98, top=0.86, bottom=0.11, wspace=0.08
        )
        self.ax_power = fig.add_subplot(grid[0])
        self.ax_cross = fig.add_subplot(grid[1])
        peak = max(self.power.max(), 1e-300)

        ax = self.ax_power
        colours = self._line_colours()
        muted = [
            np.column_stack([self.z, self.power[i]]) for i in range(self.n) if i not in colours
        ]
        if muted:
            ax.add_collection(
                LineCollection(muted, colors=plotting.MUTED_SERIES, linewidths=0.8, zorder=1)
            )
        handles = []
        for i, colour in colours.items():
            handles += ax.plot(self.z, self.power[i], color=colour, lw=1.8, label=f"Core {i}")
        ax.set_xlim(0, self.length)
        ax.set_ylim(0, 1.05 * peak if self.power.any() else 1)
        ax.set_xlabel(f"z ({self.unit})" if self.unit else "z")
        ax.set_ylabel("Power (fraction of input)" if self.normalise.get() else "Power")
        ax.grid(axis="y")
        if muted:
            handles.append(Line2D([], [], color=plotting.MUTED_SERIES, lw=1, label="Other cores"))
        if handles:
            ax.legend(
                handles=handles,
                loc="lower left",
                bbox_to_anchor=(0, 1.01),
                ncols=min(len(handles), 5),
                fontsize=8,
                handlelength=1.5,
            )
        self.cursor = ax.axvline(0, color=plotting.TEXT, lw=1, ls=(0, (4, 3)), zorder=3)
        if not self.power.any():
            ax.text(
                0.5,
                0.5,
                "The launched field is zero.\nSet an amplitude on the left.",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color=plotting.TEXT_SECONDARY,
            )

        outline = [colours.get(i, plotting.TEXT_SECONDARY) for i in range(self.n)]
        self.cross = plotting.draw_power(
            self.ax_cross, self.xy, self.pairs, self.power[:, 0] / peak, outline=outline
        )
        bar = fig.colorbar(
            self.cross.cores, ax=self.ax_cross, shrink=0.55, pad=0.02, location="bottom"
        )
        bar.set_label("Power / peak")
        bar.outline.set_visible(False)
        self.z_text = self.ax_cross.text(
            0.5, 1.03, "", transform=self.ax_cross.transAxes, ha="center", va="bottom", fontsize=10
        )

        # Only these change between frames; they are redrawn on top of a cached
        # background ("blitting"), which keeps playback smooth.
        self._animated = [self.cross.cores, *self.cross.labels, self.cursor, self.z_text]
        for artist in self._animated:
            artist.set_animated(True)
        self._background = None
        self._show_frame()
        self.plot.draw()

    def _show_frame(self) -> None:
        i = self.frame
        peak = max(self.power.max(), 1e-300)
        plotting.update_power(self.cross, self.power[:, i] / peak)
        z = self.z[i]
        self.cursor.set_xdata([z, z])
        text = f"z = {z:.4g} {self.unit}".strip()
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

    def _blit(self) -> None:
        canvas = self.plot.canvas
        if self._background is None:
            self.plot.draw()
            return
        canvas.restore_region(self._background)
        for artist in self._animated:
            self.plot.figure.draw_artist(artist)
        canvas.blit(self.plot.figure.bbox)

    # ── Playback ─────────────────────────────────────────────────────────────

    def toggle_play(self) -> None:
        if self._play_job is not None:
            self.after_cancel(self._play_job)
            self._play_job = None
            self.play_button.configure(text="▶  Play")
        else:
            if self.frame >= self.samples - 1:
                self.frame = 0
            self.play_button.configure(text="❚❚  Pause")
            self._tick()

    def _tick(self) -> None:
        start = time.perf_counter()
        step = max(1, round(self.samples * SPEEDS[self.speed.get()] / (SWEEP_SECONDS * FPS)))
        self.frame = (self.frame + step) % self.samples
        self._show_frame()
        # Leave the event loop some idle time even if a frame was slow.
        elapsed_ms = 1000 * (time.perf_counter() - start)
        self._play_job = self.after(max(10, int(1000 / FPS - elapsed_ms)), self._tick)

    def _on_slider(self, value) -> None:
        frame = int(round(float(value)))
        if not self._moving_slider and frame != self.frame:
            self.frame = frame
            self._show_frame()

    def close(self) -> None:
        if self._play_job is not None:
            self.after_cancel(self._play_job)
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

    # ── Other events ─────────────────────────────────────────────────────────

    def _set_length(self, value: float) -> None:
        self.length, self.auto_length = value, False
        self.schedule_run()

    def _auto_length(self) -> None:
        self.auto_length = True
        self.length = physics.suggested_length(self.C)
        self.length_field.set(self.length, force=True)
        self.schedule_run()

    def _set_samples(self, value: float) -> None:
        self.samples = int(value)
        self.schedule_run()

    def _on_plot_click(self, event) -> None:
        """Clicking a core in the cross-section selects / highlights it."""
        if event.inaxes is not getattr(self, "ax_cross", None) or self.n == 0:
            return
        d = np.hypot(self.xy[:, 0] - event.xdata, self.xy[:, 1] - event.ydata)
        core = int(np.argmin(d))
        if d[core] > self.cross.max_radius * 1.2:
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
        name = filedialog.asksaveasfilename(
            parent=self, defaultextension=".csv", filetypes=[("CSV", "*.csv")]
        )
        if not name:
            return
        header = ",".join(
            [f"z ({self.unit})" if self.unit else "z"] + [f"P{i}" for i in range(self.n)]
        )
        np.savetxt(
            name,
            np.column_stack([self.z, self.power.T]),
            delimiter=",",
            header=header,
            comments="",
            fmt="%.8g",
        )
