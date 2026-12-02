"""Core table: exact positions (and radius / index in geometry mode), CSV import and export."""

from __future__ import annotations

from tkinter import filedialog, messagebox, ttk

from .analysis import AnalysisWindow
from .panels import INDEX_FMT
from .selection import Selection
from .widgets import NumberField, positive

COLUMNS = ("core", "x", "y", "radius", "n_core")


class CoreTableWindow(AnalysisWindow):
    def __init__(self, app):
        super().__init__(app, "Core table", "620x560")
        self.minsize(460, 360)
        top = ttk.Frame(self, padding=(12, 10))
        top.pack(fill="x")
        self.info = ttk.Label(top)
        self.info.pack(side="left")
        ttk.Button(top, text="Export CSV…", command=self._export).pack(side="right")
        ttk.Button(top, text="Import CSV…", command=self._import).pack(side="right", padx=6)

        edit = ttk.Frame(self, padding=(12, 8))
        edit.pack(fill="x", side="bottom")
        edit.columnconfigure(1, weight=1)
        self.fields = {
            "x": NumberField(edit, 0, "x", "", on_commit=lambda v: self._set("x", v), fmt="{:.6g}"),
            "y": NumberField(edit, 1, "y", "", on_commit=lambda v: self._set("y", v), fmt="{:.6g}"),
            "radius": NumberField(
                edit,
                2,
                "Radius",
                "µm",
                on_commit=lambda v: self._set("radius_um", v),
                check=positive,
                report=app.flash_error,
            ),
            "n_core": NumberField(
                edit,
                3,
                "n_core",
                "",
                on_commit=lambda v: self._set("n_core", v),
                fmt=INDEX_FMT,
                report=app.flash_error,
                check=lambda v: (
                    None
                    if v > self.design.geometry.n_cladding
                    else "n_core must be larger than n_cladding."
                ),
            ),
        }
        self.hint = ttk.Label(edit, style="Muted.TLabel")
        self.hint.grid(row=4, column=0, columnspan=3, sticky="w", pady=(4, 0))

        frame = ttk.Frame(self, padding=(12, 0))
        frame.pack(fill="both", expand=True)
        self.table = ttk.Treeview(frame, columns=COLUMNS, show="headings", selectmode="extended")
        for column, title, width in zip(
            COLUMNS, ("Core", "x", "y", "Radius (µm)", "n_core"), (60, 110, 110, 100, 100)
        ):
            self.table.heading(column, text=title)
            self.table.column(column, width=width, anchor="e" if column != "core" else "w")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.table.bind("<<TreeviewSelect>>", lambda e: self._on_select())
        self.refresh()

    def _design_changed(self) -> None:
        if not self.winfo_exists():
            return
        if self.state() in ("iconic", "withdrawn"):
            self._stale = True
        else:
            self.refresh()  # unlike analysis windows, stay open for an empty design

    def refresh(self) -> None:
        geometry = self.design.is_geometry
        unit = "µm" if geometry else "arbitrary units"
        self.info.configure(text=f"{self.design.n_cores} cores · positions in {unit}")
        self.table.configure(displaycolumns=COLUMNS if geometry else COLUMNS[:3])
        for key in ("x", "y"):
            self.fields[key].unit_label.configure(text="µm" if geometry else "")
        for key in ("radius", "n_core"):
            state = "!disabled" if geometry else "disabled"
            self.fields[key].entry.state([state])
        selected = [s for s in self.table.selection() if int(s) < self.design.n_cores]
        self.table.delete(*self.table.get_children())
        for i, c in enumerate(self.design.cores):
            values = (i, f"{c.x:.6g}", f"{c.y:.6g}", f"{c.radius_um:.6g}", f"{c.n_core:.8g}")
            self.table.insert("", "end", iid=str(i), values=values)
        if selected:
            self.table.selection_set(selected)
        self._show_fields()

    def _rows(self) -> list[int]:
        return [int(s) for s in self.table.selection()]

    def _show_fields(self) -> None:
        rows = self._rows()
        core = self.design.cores[rows[0]] if len(rows) == 1 else None
        for key, attribute in (
            ("x", "x"),
            ("y", "y"),
            ("radius", "radius_um"),
            ("n_core", "n_core"),
        ):
            self.fields[key].set(getattr(core, attribute) if core else None, force=True)
        self.hint.configure(
            text="Select a row to edit it; select several to select them on the canvas."
            if core is None
            else f"Editing core {rows[0]} (Enter applies)."
        )

    def _on_select(self) -> None:
        self._show_fields()
        selection = Selection.cores(self._rows())
        if selection != self.app.selection:
            self.app.select(selection)

    def _set(self, attribute: str, value: float) -> None:
        rows = self._rows()
        if len(rows) == 1:
            self.app.edit(lambda d: setattr(d.cores[rows[0]], attribute, value))

    def _import(self) -> None:
        name = filedialog.askopenfilename(
            parent=self, filetypes=[("CSV", "*.csv"), ("All files", "*.*")]
        )
        if not name:
            return
        try:
            cores = self.design.read_cores_csv(name)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not import", str(error), parent=self)
            return
        replace = True
        if self.design.n_cores:
            replace = messagebox.askyesnocancel(
                "Import cores",
                f"Import {len(cores)} cores.\n\nReplace the current cores?\n"
                "(Yes replaces them, No adds the new cores to the design.)",
                parent=self,
            )
            if replace is None:
                return

        def apply(design):
            if replace:
                design.clear()
            design.cores.extend(cores)

        self.app.selection = None
        self.app.edit(apply, refit=True)

    def _export(self) -> None:
        name = filedialog.asksaveasfilename(
            parent=self, defaultextension=".csv", filetypes=[("CSV", "*.csv")]
        )
        if name:
            self.design.export_cores_csv(name)
