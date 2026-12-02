"""Right-hand properties panel: edit the selection and the design settings in place."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import numpy as np

from .. import physics
from .widgets import NumberField, ScrollableFrame, Tooltip, positive

WRAP = 230  # wrap length of explanatory text [pixels]
INDEX_FMT = "{:.8g}"  # refractive indices need more digits than other fields


class PropertiesPanel(ScrollableFrame):
    """Scrolls when its sections do not fit the window height."""

    def __init__(self, parent, app):
        super().__init__(parent, width=280, padding=(14, 12, 14, 12))
        self.app = app
        self.content.columnconfigure(0, weight=1)
        self.selection_box = self._box(0)
        ttk.Separator(self.content).grid(row=1, column=0, sticky="ew", pady=12)
        self.settings_box = self._box(2)
        ttk.Separator(self.content).grid(row=3, column=0, sticky="ew", pady=12)
        self.summary_box = self._box(4)

        self.fields: dict[str, NumberField] = {}
        self.readouts: dict[str, ttk.Label] = {}
        self._selection_layout = None
        self._settings_layout = None

    def _box(self, row: int) -> ttk.Frame:
        box = ttk.Frame(self.content)
        box.grid(row=row, column=0, sticky="new")
        box.columnconfigure(1, weight=1)
        return box

    @property
    def design(self):
        return self.app.design

    # ── Refresh ──────────────────────────────────────────────────────────────

    def refresh(self, live: bool = False) -> None:
        """Rebuild a section only if its layout changed, then update all values.

        live=True (while dragging) only updates the numbers of the selection.
        """
        if live:
            self._update_values()
            return
        selection_layout = (self.app.selection, self.design.mode)
        if selection_layout != self._selection_layout:
            self._selection_layout = selection_layout
            self._build_selection()
        if self.design.mode != self._settings_layout:
            self._settings_layout = self.design.mode
            self._build_settings()
        self._update_values()
        self._build_summary()

    def focus_first(self) -> None:
        """Put the cursor in the first editable field of the selection."""
        entries = [f.entry for f in self.fields.values() if f.entry.master is self.selection_box]
        if entries:
            entries[0].focus_set()
            entries[0].select_range(0, "end")

    # ── Helpers to build rows ────────────────────────────────────────────────

    @staticmethod
    def _clear(box: ttk.Frame) -> None:
        for child in box.winfo_children():
            child.destroy()

    def _heading(self, box, text: str, row: int = 0) -> None:
        ttk.Label(box, text=text, style="Section.TLabel").grid(
            row=row, column=0, columnspan=3, sticky="w", pady=(0, 6)
        )

    def _note(self, box, text: str, row: int, style: str = "Muted.TLabel") -> ttk.Label:
        label = ttk.Label(box, text=text, style=style, wraplength=WRAP, justify="left")
        label.grid(row=row, column=0, columnspan=3, sticky="w", pady=2)
        return label

    def _field(self, key, box, row, label, unit, on_commit, check=None, fmt="{:.6g}"):
        self.fields[key] = NumberField(
            box,
            row,
            label,
            unit,
            on_commit=on_commit,
            check=check,
            report=self.app.flash_error,
            fmt=fmt,
        )

    def _readout(self, key, box, row, label) -> None:
        ttk.Label(box, text=label).grid(row=row, column=0, sticky="w", pady=2)
        value = ttk.Label(box, style="Muted.TLabel")
        value.grid(row=row, column=1, columnspan=2, sticky="w", padx=(6, 0), pady=2)
        self.readouts[key] = value

    def _forget_fields(self, box) -> None:
        self.fields = {k: f for k, f in self.fields.items() if f.entry.master is not box}
        self.readouts = {k: r for k, r in self.readouts.items() if r.master is not box}

    # ── Selection section ────────────────────────────────────────────────────

    def _build_selection(self) -> None:
        box = self.selection_box
        self._forget_fields(box)
        self._clear(box)
        selection = self.app.selection
        if selection is None:
            self._heading(box, "Nothing selected")
            self._note(
                box,
                "Click a core or coupling to edit it here. "
                "Double-click jumps straight to its first field.",
                1,
            )
            return
        if selection.is_core:
            self._build_core(box, selection.key)
        elif selection.is_group:
            self._build_group(box, selection.core_indices)
        else:
            self._build_coupling(box, *selection.key)

    def _build_group(self, box, indices: tuple[int, ...]) -> None:
        """Several cores: move, rotate, scale or align them together."""
        self._heading(box, f"{len(indices)} cores selected")
        unit = "µm" if self.design.is_geometry else ""
        row = 1

        def action_row(label, entries, button, command):
            """A caption line, then entry boxes and a button on the next line."""
            nonlocal row
            ttk.Label(box, text=label).grid(row=row, column=0, columnspan=3, sticky="w")
            frame = ttk.Frame(box)
            frame.grid(row=row + 1, column=0, columnspan=3, sticky="ew", pady=(2, 6))
            variables = []
            for default, prefix, suffix in entries:
                if prefix:
                    ttk.Label(frame, text=prefix, style="Muted.TLabel").pack(
                        side="left", padx=(0, 2)
                    )
                var = tk.StringVar(value=default)
                ttk.Entry(frame, textvariable=var, width=6, justify="right").pack(side="left")
                ttk.Label(frame, text=suffix, style="Muted.TLabel").pack(side="left", padx=(2, 8))
                variables.append(var)

            def run():
                try:
                    values = [float(v.get().replace(",", ".")) for v in variables]
                except ValueError:
                    self.app.flash_error("Enter numbers to transform the selection.")
                    return
                command(*values)

            ttk.Button(frame, text=button, command=run).pack(side="right")
            row += 2

        action_row(
            f"Move by ({unit})" if unit else "Move by",
            [(f"{self.design.pitch:g}", "x", ""), ("0", "y", "")],
            "Move",
            lambda dx, dy: self.app.transform_selection(shift=(dx, dy)),
        )
        action_row(
            "Rotate about their centre",
            [("60", "", "°")],
            "Rotate",
            lambda a: self.app.transform_selection(angle_deg=a),
        )
        action_row(
            "Scale about their centre",
            [("1.1", "", "×")],
            "Scale",
            lambda f: self.app.transform_selection(scale=f),
        )
        for text, axis in (("Align horizontally", "horizontal"), ("Align vertically", "vertical")):
            ttk.Button(box, text=text, command=lambda a=axis: self.app.align_selection(a)).grid(
                row=row, column=0, columnspan=3, sticky="ew", pady=1
            )
            row += 1
        if self.design.is_geometry:
            self._note(box, "Set for all selected cores (blank if they differ):", row)
            self._field(
                "group_radius",
                box,
                row + 1,
                "Radius",
                "µm",
                lambda v: self.app.set_for_selection("radius_um", v),
                positive,
            )
            self._field(
                "group_n_core",
                box,
                row + 2,
                "n_core",
                "",
                lambda v: self.app.set_for_selection("n_core", v),
                self._check_n_core,
                INDEX_FMT,
            )
            row += 3
        ttk.Button(
            box, text="Delete cores", command=lambda: self.app.delete(self.app.selection)
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(10, 0))
        self._note(box, "Shift-click adds or removes cores; arrow keys nudge them.", row + 1)

    def _build_core(self, box, index: int) -> None:
        geometry = self.design.is_geometry
        unit = "µm" if geometry else ""
        self._heading(box, f"Core {index}")

        def set_attr(name):
            return lambda v: self.app.edit(lambda d: setattr(d.cores[index], name, v))

        self._field("x", box, 1, "x", unit, set_attr("x"), fmt="{:.4g}")
        self._field("y", box, 2, "y", unit, set_attr("y"), fmt="{:.4g}")
        if geometry:
            self._field("radius", box, 3, "Radius", "µm", set_attr("radius_um"), positive)
            self._field(
                "n_core", box, 4, "n_core", "", set_attr("n_core"), self._check_n_core, INDEX_FMT
            )
            self._readout("V", box, 5, "V number")
            self._readout("n_eff", box, 6, "n_eff")
            self._readout("mfd", box, 7, "MFD")
            self.readouts["warning"] = self._note(box, "", 8, "Warning.TLabel")
        else:
            self._readout("degree", box, 3, "Couplings")
        ttk.Button(
            box, text="Delete core", command=lambda: self.app.delete(self.app.selection)
        ).grid(row=9, column=0, columnspan=3, sticky="w", pady=(10, 0))

    def _build_coupling(self, box, i: int, j: int) -> None:
        self._heading(box, f"Coupling {i} – {j}")
        if self.design.is_geometry:
            self._readout("kappa", box, 1, "κ")
            self._readout("distance", box, 2, "Distance")
            self._readout("transfer", box, 3, "Transfer length")
            self._note(
                box,
                "Computed from the core geometry. Transfer length is "
                "π / (2κ), the full-exchange length of an isolated pair.",
                4,
            )
            return
        self._field(
            "kappa", box, 1, "κ", "", lambda v: self.app.edit(lambda d: d.set_coupling(i, j, v))
        )
        ttk.Button(
            box, text="Delete coupling", command=lambda: self.app.delete(self.app.selection)
        ).grid(row=2, column=0, columnspan=3, sticky="w", pady=(10, 0))

    def _check_n_core(self, value: float) -> str | None:
        n_clad = self.design.geometry.n_cladding
        return None if value > n_clad else f"n_core must be larger than n_cladding ({n_clad})."

    # ── Settings section ─────────────────────────────────────────────────────

    def _build_settings(self) -> None:
        box = self.settings_box
        self._forget_fields(box)
        self._clear(box)
        if not self.design.is_geometry:
            self._heading(box, "Topology settings")
            self._field(
                "default_coupling",
                box,
                1,
                "New coupling κ",
                "",
                lambda v: self.app.edit(lambda d: setattr(d, "default_coupling", v)),
            )
            self._note(box, "Positions are only for drawing; couplings are entered by hand.", 2)
            return

        self._heading(box, "Geometry settings")

        def set_geometry(name):
            return lambda v: self.app.edit(lambda d: setattr(d.geometry, name, v))

        self._field(
            "n_cladding",
            box,
            1,
            "n_cladding",
            "",
            set_geometry("n_cladding"),
            self._check_n_cladding,
            INDEX_FMT,
        )
        self._field(
            "wavelength", box, 2, "Wavelength", "µm", set_geometry("wavelength_um"), positive
        )
        self._field(
            "default_radius",
            box,
            3,
            "New core radius",
            "µm",
            set_geometry("default_radius_um"),
            positive,
        )
        self._field(
            "default_n_core",
            box,
            4,
            "New core n",
            "",
            set_geometry("default_n_core"),
            self._check_n_core,
            INDEX_FMT,
        )
        self._field(
            "pitch", box, 5, "Lattice pitch", "µm", set_geometry("default_pitch_um"), positive
        )
        self._field(
            "threshold",
            box,
            6,
            "Draw κ above",
            "% max",
            lambda v: self.app.edit(lambda d: setattr(d.geometry, "display_threshold", v / 100)),
            lambda v: None if 0 <= v < 100 else "Use a percentage from 0 to 100.",
        )
        apply = ttk.Button(box, text="Apply to all cores", command=self.app.apply_defaults_to_all)
        apply.grid(row=7, column=0, columnspan=3, sticky="w", pady=(8, 0))
        Tooltip(apply, "Give every core the new-core radius and index above")

    def _check_n_cladding(self, value: float) -> str | None:
        indices = [c.n_core for c in self.design.cores] + [self.design.geometry.default_n_core]
        if value >= min(indices):
            return f"n_cladding must be below every core index (lowest is {min(indices)})."
        return None

    # ── Values ───────────────────────────────────────────────────────────────

    def _set(self, key: str, value) -> None:
        if key in self.fields:
            self.fields[key].set(value)

    def _show(self, key: str, text: str) -> None:
        if key in self.readouts:
            self.readouts[key].configure(text=text)

    def _update_values(self) -> None:
        design, selection = self.design, self.app.selection
        g = design.geometry
        self._set("default_coupling", design.default_coupling)
        self._set("n_cladding", g.n_cladding)
        self._set("wavelength", g.wavelength_um)
        self._set("default_radius", g.default_radius_um)
        self._set("default_n_core", g.default_n_core)
        self._set("pitch", g.default_pitch_um)
        self._set("threshold", 100 * g.display_threshold)

        if selection is None:
            return
        if selection.is_group:
            cores = [design.cores[i] for i in selection.core_indices]
            for key, attribute in (("group_radius", "radius_um"), ("group_n_core", "n_core")):
                values = {getattr(c, attribute) for c in cores}
                self._set(key, values.pop() if len(values) == 1 else None)
            return
        if selection.is_core:
            core = design.cores[selection.key]
            self._set("x", core.x)
            self._set("y", core.y)
            self._set("radius", core.radius_um)
            self._set("n_core", core.n_core)
            degree = sum(selection.key in pair for pair in design.couplings)
            self._show("degree", str(degree))
            if design.is_geometry:
                mode = physics.core_mode(core, g)
                self._show("V", f"{mode.V:.3f}")
                self._show("n_eff", f"{mode.n_eff:.6f}")
                self._show("mfd", f"{2 * mode.mode_field_radius_um:.2f} µm")
                warnings = []
                if not mode.single_mode:
                    warnings.append("V > 2.405: this core is multimode; only LP01 is modelled.")
                if any(selection.key in p for p in physics.overlapping_pairs(design)):
                    warnings.append("Overlaps another core: coupled-mode theory does not apply.")
                self._show("warning", "\n".join(warnings))
        else:
            i, j = selection.key
            if design.is_geometry:
                kappa = self.app.matrix()[i, j]
                distance = np.hypot(
                    design.cores[i].x - design.cores[j].x, design.cores[i].y - design.cores[j].y
                )
                self._show("kappa", f"{kappa:.4g} 1/m")
                self._show("distance", f"{distance:.2f} µm")
                self._show("transfer", format_length(np.pi / (2 * kappa)) if kappa > 0 else "∞")
            else:
                self._set("kappa", design.couplings.get((i, j)))

    # ── Summary section ──────────────────────────────────────────────────────

    def _build_summary(self) -> None:
        box = self.summary_box
        self._clear(box)
        design = self.design
        self._heading(box, "Design")
        n_couplings = len(self.app.display_pairs())
        word = "drawn couplings" if design.is_geometry else "couplings"
        self._note(box, f"{design.n_cores} cores · {n_couplings} {word}", 1, "TLabel")
        if not design.is_geometry or design.n_cores < 2:
            return
        C = self.app.matrix()
        kappa_max = np.abs(C - np.diag(np.diag(C))).max()
        lines = [f"Strongest κ: {kappa_max:.4g} 1/m"]
        if kappa_max > 0:
            lines.append(f"Transfer length: {format_length(np.pi / (2 * kappa_max))}")
        if np.ptp(np.diag(C)) > 0:
            lines.append(f"β mismatch: {np.ptp(np.diag(C)):.4g} 1/m")
        self._note(box, "\n".join(lines), 2)
        problems = []
        overlaps = physics.overlapping_pairs(design)
        if overlaps:
            problems.append(f"⚠ {len(overlaps)} overlapping core pair(s), shown in red.")
        multimode = [
            i
            for i, c in enumerate(design.cores)
            if not physics.core_mode(c, design.geometry).single_mode
        ]
        if multimode:
            problems.append(f"⚠ {len(multimode)} multimode core(s) (V > 2.405).")
        if problems:
            self._note(box, "\n".join(problems), 3, "Warning.TLabel")


def format_length(metres: float) -> str:
    """Human-friendly length: 12.3 mm, 4.56 m, 1.2 km."""
    if metres >= 1e3:
        return f"{metres / 1e3:.3g} km"
    if metres >= 1:
        return f"{metres:.3g} m"
    if metres >= 1e-3:
        return f"{metres * 1e3:.3g} mm"
    return f"{metres * 1e6:.3g} µm"
