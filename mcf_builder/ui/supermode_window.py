"""Supermode browser: a list of modes, one large mode view and a gallery of all modes.

Modes are numbered M0, M1, … from the highest β (the in-phase fundamental) down.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import numpy as np

from .. import physics, plotting
from . import theme
from .analysis import AnalysisWindow
from .widgets import FigurePanel

PAGE_SIZE = 16


class SupermodeWindow(AnalysisWindow):
    settings_key = "supermodes"

    def __init__(self, app):
        super().__init__(app, "Supermodes", "1040x680")
        self.current = 0
        self.page = 0
        self.display = tk.StringVar(self, self.saved_settings().get("display", "circles"))
        self._sampling = {}  # field samplings per resolution, reset when the design changes
        self._single = None  # (drawing, title) of the circles view, updated in place

        top = ttk.Frame(self, padding=(12, 10))
        top.pack(fill="x")
        self.info = ttk.Label(top)
        self.info.pack(side="left")
        ttk.Button(top, text="Save figure…", command=self._save).pack(side="right")
        # Field pictures need physical cores, so this switch exists only in geometry mode.
        self.display_bar = ttk.Frame(top)
        ttk.Label(self.display_bar, text="Show").pack(side="left", padx=(0, 6))
        for value, text in (("circles", "Circles"), ("field", "Field")):
            ttk.Radiobutton(
                self.display_bar,
                text=text,
                value=value,
                variable=self.display,
                style=theme.TOGGLE,
                command=self._on_display_change,
            ).pack(side="left", padx=1)

        body = ttk.Frame(self, padding=(12, 0, 12, 0))
        body.pack(fill="both", expand=True)
        body.rowconfigure(0, weight=1)
        body.columnconfigure(2, weight=1)

        self.listing = ttk.Treeview(
            body, columns=("mode", "beta", "note"), show="headings", selectmode="browse", height=20
        )
        for column, text, width, anchor in [
            ("mode", "Mode", 56, "w"),
            ("beta", "β", 100, "e"),
            ("note", "", 100, "w"),
        ]:
            self.listing.heading(column, text=text)
            self.listing.column(column, width=width, anchor=anchor, stretch=False)
        scroll = ttk.Scrollbar(body, orient="vertical", command=self.listing.yview)
        self.listing.configure(yscrollcommand=scroll.set)
        self.listing.grid(row=0, column=0, sticky="ns")
        scroll.grid(row=0, column=1, sticky="ns")
        self.listing.bind("<<TreeviewSelect>>", self._on_list_select)

        self.tabs = ttk.Notebook(body)
        self.tabs.grid(row=0, column=2, sticky="nsew", padx=(12, 0))
        self.single = FigurePanel(self.tabs, figsize=(6, 5))
        self.gallery_tab = ttk.Frame(self.tabs)
        self.tabs.add(self.single, text="Selected mode")
        self.tabs.add(self.gallery_tab, text="All modes")
        self.gallery = FigurePanel(self.gallery_tab, figsize=(7, 5))
        self.gallery.pack(fill="both", expand=True)
        pager = ttk.Frame(self.gallery_tab, padding=4)
        pager.pack(fill="x", side="bottom", before=self.gallery)
        self.prev_button = ttk.Button(pager, text="◀ Previous", command=lambda: self._page(-1))
        self.next_button = ttk.Button(pager, text="Next ▶", command=lambda: self._page(1))
        self.page_label = ttk.Label(pager, style="Muted.TLabel")
        self.prev_button.pack(side="left")
        self.page_label.pack(side="left", padx=10)
        self.next_button.pack(side="left")
        ttk.Label(pager, text="Click a mode to open it", style="Muted.TLabel").pack(side="right")
        self.tabs.bind("<<NotebookTabChanged>>", lambda e: self._draw_visible_tab())
        self.gallery.canvas.mpl_connect("button_press_event", self._on_gallery_click)
        self.single.canvas.mpl_connect("scroll_event", self._on_scroll)

        bottom = ttk.Frame(self, padding=(12, 6))
        bottom.pack(fill="x", side="bottom", before=body)
        ttk.Label(bottom, text="↑/↓ or scroll to step through modes", style="Muted.TLabel").pack(
            side="left"
        )
        self.live_note(bottom).pack(side="right")
        self.bind("<Left>", lambda e: self.show_mode(self.current - 1))
        self.bind("<Right>", lambda e: self.show_mode(self.current + 1))
        self.refresh()

    # ── Data ─────────────────────────────────────────────────────────────────

    @property
    def show_fields(self) -> bool:
        return self.physical_units and self.display.get() == "field"

    def _on_display_change(self) -> None:
        self.save_settings({"display": self.display.get()})
        self._draw_single()
        self._draw_visible_tab()

    def _field_sampling(self, pixels: int):
        if pixels not in self._sampling:
            self._sampling[pixels] = plotting.field_sampling(self.design, pixels)
        return self._sampling[pixels]

    def refresh(self) -> None:
        self._sampling = {}
        if self.physical_units:
            self.display_bar.pack(side="right", padx=(0, 16))
        else:
            self.display_bar.pack_forget()
        self.modes = physics.supermodes(self.app.matrix())
        self.xy = self.design.positions()
        self.pairs = self.app.display_pairs()
        n = len(self.modes)
        self.current = min(self.current, n - 1)
        self.page = min(self.page, (n - 1) // PAGE_SIZE)
        unit = "1/m, relative to the mean core β" if self.physical_units else "eigenvalue of C"
        self.info.configure(text=f"{n} supermodes  ·  β in {unit}  ·  M0 has the highest β")

        rows = self.listing.get_children()
        if len(rows) != n:
            self.listing.delete(*rows)
        for m, beta in enumerate(self.modes.betas):
            values = (f"M{m}", f"{beta:.6g}", "degenerate" if self.modes.degenerate[m] else "")
            if len(rows) == n:
                self.listing.item(str(m), values=values)
            else:
                self.listing.insert("", "end", iid=str(m), values=values)
        self.show_mode(self.current)
        self._draw_visible_tab()

    def show_mode(self, m: int) -> None:
        m = int(np.clip(m, 0, len(self.modes) - 1))
        self.current = m
        if self.listing.selection() != (str(m),):
            self.listing.selection_set(str(m))
            self.listing.see(str(m))
        self._draw_single()

    def _title(self, m: int) -> str:
        title = f"M{m}   β = {self.modes.betas[m]:.5g}"
        return title + "  (degenerate)" if self.modes.degenerate[m] else title

    # ── Drawing ──────────────────────────────────────────────────────────────

    def _draw_visible_tab(self) -> None:
        """The gallery is only drawn while its tab is shown (it can be slow)."""
        if self.tabs.index("current") == 1:
            self._draw_gallery()

    def _draw_single(self) -> None:
        vector = self.modes.vectors[:, self.current]
        if not self.show_fields and self._single is not None:
            drawing, title = self._single
            if len(drawing.cores.get_offsets()) == len(self.xy):  # same cores: update
                plotting.relocate(drawing, title.axes, self.xy, self.pairs)
                plotting.update_field(drawing, vector)
                title.set_text(self._title(self.current))
                self.single.draw()
                return
        self._single = None
        fig = self.single.figure
        fig.clear()
        ax = fig.add_axes([0.03, 0.03, 0.84 if self.show_fields else 0.94, 0.86])
        if self.show_fields:
            picture = plotting.draw_field_picture(
                ax, self.design, vector, signed=True, sampling=self._field_sampling(220)
            )
            bar = fig.colorbar(picture.image, ax=ax, shrink=0.6, pad=0.02, ticks=[-1, 0, 1])
            bar.ax.set_yticklabels(["−", "0", "+"])
            bar.set_label("Field (normalised)")
            bar.outline.set_visible(False)
        else:
            drawing = plotting.draw_field(ax, self.xy, self.pairs, vector)
            plotting.sign_legend(ax, loc="upper right", bbox_to_anchor=(1.0, 1.12))
        title = ax.set_title(self._title(self.current), fontsize=12, pad=12)
        if not self.show_fields:
            self._single = (drawing, title)
        self.single.draw()

    def _draw_gallery(self) -> None:
        fig = self.gallery.figure
        fig.clear()
        n = len(self.modes)
        first = self.page * PAGE_SIZE
        shown = range(first, min(first + PAGE_SIZE, n))
        cols = int(np.ceil(np.sqrt(len(shown))))
        rows = int(np.ceil(len(shown) / cols))
        self._gallery_axes = {}
        for k, m in enumerate(shown):
            ax = fig.add_subplot(rows, cols, k + 1)
            if self.show_fields:
                plotting.draw_field_picture(
                    ax,
                    self.design,
                    self.modes.vectors[:, m],
                    signed=True,
                    sampling=self._field_sampling(90),
                    labels=False,
                )
            else:
                plotting.draw_field(
                    ax, self.xy, self.pairs, self.modes.vectors[:, m], labels=len(self.xy) <= 19
                )
            ax.set_title(
                self._title(m).replace("   ", "\n").replace("  (degenerate)", " ·deg"), fontsize=8
            )
            self._gallery_axes[ax] = m
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.08, top=0.93, hspace=0.55)
        fig.legend(
            handles=plotting.sign_handles(),
            loc="lower center",
            ncols=2,
            title="Field sign",
            title_fontsize=8,
            fontsize=8,
        )
        pages = (n - 1) // PAGE_SIZE + 1
        self.page_label.configure(
            text=f"Modes {first}–{shown[-1]} of {n}  ·  page {self.page + 1}/{pages}"
        )
        self.prev_button.state(["!disabled"] if self.page > 0 else ["disabled"])
        self.next_button.state(["!disabled"] if self.page < pages - 1 else ["disabled"])
        self.gallery.draw()

    # ── Events ───────────────────────────────────────────────────────────────

    def _page(self, step: int) -> None:
        self.page += step
        self._draw_gallery()

    def _on_list_select(self, _event) -> None:
        selected = self.listing.selection()
        if selected and int(selected[0]) != self.current:
            self.current = int(selected[0])
            self._draw_single()

    def _on_gallery_click(self, event) -> None:
        m = self._gallery_axes.get(event.inaxes)
        if m is not None:
            self.tabs.select(0)
            self.show_mode(m)

    def _on_scroll(self, event) -> None:
        self.show_mode(self.current + (1 if event.button == "down" else -1))

    def _save(self) -> None:
        figure = self.single.figure if self.tabs.index("current") == 0 else self.gallery.figure
        self.save_figure(figure)
