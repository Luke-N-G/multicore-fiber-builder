[![DOI](https://zenodo.org/badge/1280358822.svg)](https://doi.org/10.5281/zenodo.20848303)

# MCF Graphical Builder

Interactive GUI for building and analyzing **multicore fibers**.

Design coupled-core structures either by defining the topology and couplings by hand, or by placing physical cores and computing their couplings from the geometry. Then inspect the coupling matrix, the supermodes and the propagation dynamics. The analysis windows update live as you edit the design.

---

## Features

- Place, drag and delete cores; zoom, pan, fit view and snap to grid
- **Topology mode**: couplings entered by hand
- **Geometry mode**: couplings (1/m) computed from core radius, index and spacing with coupled-mode theory, including the β mismatch of non-identical cores
- Lattice generator: hexagonal (any number of rings), square, ring, line; replace the design or add next to it
- Properties panel to edit the selected core or coupling and the design settings in place
- Undo / redo, save / load designs as JSON, export the canvas as PNG, PDF or SVG
- Analysis windows:
  - **Coupling matrix**: heatmap and table, copy or export to CSV
  - **Supermodes**: list, single-mode view and gallery of all modes
  - **Propagation**: launch per core or per supermode (amplitude and phase), power versus z, animated cross-section, CSV export

---

## Screenshots

### Main window

![Main window](docs/assets/main-window.png)

### Geometry editor

![Geometry editor](docs/assets/core-editor.png)

### Supermode browser

![Supermode browser](docs/assets/supermode-browser.png)

### Propagation

![Propagation](docs/assets/excitation-builder.png)

![Propagation](docs/assets/propagation-animation.gif)

---

## Installation

```bash
git clone https://github.com/Luke-N-G/mcf-graphical-builder.git
cd mcf-graphical-builder
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
# .venv\Scripts\activate    # Windows

pip install -r requirements.txt
```

Requires Python 3.10+, NumPy, SciPy, Matplotlib 3.10+ and [sv-ttk](https://github.com/rdbende/Sun-Valley-ttk-theme) (the app falls back to a built-in theme if sv-ttk is missing).

---

## Run

```bash
python main.py
# or
python -m mcf_builder
```

The previous single-file version is kept as `app.py` for reference.

---

## Quick use

### Choose a design mode

Use the **Topology / Geometry** switch in the toolbar. Switching rescales the positions so the core spacing fits the new units (arbitrary units ↔ µm).

### Build a structure

| Tool | Key | What it does |
|---|---|---|
| Select | V | Select cores or couplings; drag cores to move them |
| Add core | A | Click empty space to add a core |
| Add coupling | C | Click two cores to connect them (topology mode) |
| Delete | D | Click a core or coupling to delete it |

- **Generate lattice…** (Ctrl+L) creates hexagonal, square, ring or line arrangements with a live preview.
- Edit the selected core or coupling in the panel on the right (double-click jumps there).
- Scroll to zoom, right- or middle-drag to pan, **F** to fit the view.
- Ctrl+Z / Ctrl+Y undo and redo; Ctrl+S saves. **Help → Keyboard shortcuts** lists everything.

### Analyse

The buttons at the top right open **Coupling matrix** (Ctrl+K), **Supermodes** (Ctrl+M) and **Propagation** (Ctrl+P).

Supermodes are numbered M0, M1, … from the highest β, so M0 is the in-phase fundamental.

In the propagation window, choose the launch condition per core or per supermode, set the length (or press **Auto**), and press **Play** (or Space).

Example designs are in `examples/`.

---

## Geometry mode

Each core has a position, radius and refractive index. The design settings set the cladding index, the wavelength and the defaults for new cores.

Each core is treated as a weakly guiding step-index fibre carrying its LP01 mode. The model solves the LP01 eigenvalue equation for every core, then builds the coupled-mode matrix:

- Off-diagonal: κᵢⱼ from the scalar overlap integral of the two modes. Non-identical cores are symmetrised as √(κᵢⱼκⱼᵢ). For identical cores this reduces to the textbook result κ = √(2Δ)/a · U²/V³ · K₀(Wd/a)/K₁²(W).
- Diagonal: βᵢ − mean(β), so cores with different radius or index are detuned.

κ is in 1/m and z is in metres. Couplings weaker than a set fraction of the strongest one are not drawn (by default 2 %).

The canvas warns about overlapping cores (red outline), where coupled-mode theory does not apply. The properties panel warns about multimode cores (V > 2.405), where only LP01 is modelled. The model is meant for interactive design and exploration, not as a replacement for a full electromagnetic solver.

---

## Project layout

```
main.py                 start the app
mcf_builder/
  model.py              design data (cores, couplings, settings), JSON save/load
  history.py            undo / redo
  lattices.py           lattice generators
  physics.py            core modes, coupling matrix, supermodes, propagation
  plotting.py           shared Matplotlib drawing and colours
  ui/
    main_window.py      main window, menus, shortcuts, edit handling
    canvas.py           interactive drawing canvas
    panels.py           properties panel
    dialogs.py          lattice dialog, shortcut list
    matrix_window.py    coupling matrix viewer
    supermode_window.py supermode browser
    propagation_window.py  propagation and animation
    widgets.py, theme.py, analysis.py, selection.py   small helpers
tests/                  pytest suite for the model, lattices and physics
examples/               example designs
app.py                  previous single-file version (backup)
```

`model.py`, `lattices.py` and `physics.py` contain no GUI code, so they can also be used from scripts or notebooks:

```python
from mcf_builder import lattices, physics
from mcf_builder.model import DesignMode, FiberDesign

design = FiberDesign()
design.set_mode(DesignMode.GEOMETRY)
for x, y in lattices.hexagonal(1, pitch=25.0).positions:
    design.add_core(x, y)
C = physics.coupling_matrix(design)  # 1/m
modes = physics.supermodes(C)
```

---

## Development

```bash
pip install pytest ruff
pytest          # run the tests
ruff check .    # lint
ruff format .   # format
```

---

## Roadmap

- Nonlinear coupling
- Coupling between higher-order modes (multimode cores)
- Fibre bending and twist

---

## License

MIT Licence
