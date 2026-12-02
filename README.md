[![DOI](https://zenodo.org/badge/1280358822.svg)](https://doi.org/10.5281/zenodo.20848303)

# MCF Graphical Builder

Interactive GUI for building and analyzing **multicore fibers**.

Design coupled-core structures either by defining the topology and couplings by hand, or by placing physical cores and computing their couplings from the geometry. Then inspect the coupling matrix, the supermodes and the propagation dynamics. The analysis windows update live as you edit the design.

---

## Features

- Place, drag and delete cores; box-select, Shift-click, copy / paste, nudge, and move / rotate / scale / align groups of cores; zoom, pan, fit view and snap to grid
- Core table with exact positions and CSV import / export
- **Topology mode**: couplings entered by hand
- **Geometry mode**: couplings (1/m) computed from core radius, index and spacing with coupled-mode theory, including the β mismatch of non-identical cores
- Lattice generator: hexagonal (any number of rings), square, ring, line; replace the design or add next to it
- Properties panel to edit the selected core or coupling and the design settings in place
- Undo / redo, save / load designs as JSON (including the analysis settings), export the canvas as PNG, PDF or SVG
- Analysis windows:
  - **Coupling matrix**: heatmap and table, copy or export to CSV
  - **Supermodes**: list, single-mode view and gallery of all modes, as circles or (geometry mode) real field pictures
  - **Sweep** (geometry mode): coupling, coupling length, supermode β and supermode group delay versus wavelength, pitch, core radius or index; find the value that gives a target coupling and apply it
  - **Propagation**: continuous wave or pulses; launch per core or per supermode (amplitude and phase); power or pulse energy versus z as curves or as a heatmap with one lane per core (linear or dB), pulse shapes at any z; animated cross-section as circles or real field; optional Kerr nonlinearity; CSV export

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

### Sweep

![Sweep](docs/assets/sweep.png)

### Pulse propagation

A 1 ps pulse at 500 W launched into the centre core: the Kerr effect keeps most of the light there.

![Pulse propagation](docs/assets/pulse-propagation.png)

---

## Installation

### Windows: ready-to-run program

Download `MCF-Builder-<version>-windows.exe` from the [latest release](https://github.com/Luke-N-G/multicore-fiber-builder/releases/latest) and double-click it; nothing else needs to be installed. It takes a few seconds to start, while it unpacks itself.

The program is not signed, so Windows SmartScreen may warn that it comes from an unknown publisher: click **More info → Run anyway**.

### From the source code (any system)

```bash
git clone https://github.com/Luke-N-G/multicore-fiber-builder.git
cd multicore-fiber-builder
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

`python main.py --self-test` opens every window once and closes again (exit code 0 if all went well); the release workflow uses it to check the Windows executable.

---

## Quick use

### Choose a design mode

Use the **Topology / Geometry** switch in the toolbar. Switching rescales the positions so the core spacing fits the new units (arbitrary units ↔ µm).

### Build a structure

| Tool | Key | What it does |
|---|---|---|
| Select | V | Select cores or couplings; drag cores to move them; drag on empty space to select a group |
| Add core | A | Click empty space to add a core |
| Add coupling | C | Click two cores to connect them (topology mode) |
| Delete | D | Click a core or coupling to delete it |

- **Generate lattice…** (Ctrl+L) creates hexagonal, square, ring or line arrangements with a live preview.
- Edit the selected core or coupling in the panel on the right (double-click jumps there).
- Select several cores by dragging a box on empty space, or Shift-click to add and remove cores. The panel then offers move, rotate, scale and align for the group, and (geometry mode) a common radius or index. Dragging any selected core moves the whole group.
- Ctrl+C / Ctrl+V / Ctrl+D copy, paste and duplicate cores; arrow keys nudge them (Shift for larger steps); Ctrl+A selects all. Right-click opens a menu with these actions.
- **Edit → Core table…** (Ctrl+T) lists exact positions (and radius and index in geometry mode), and imports or exports cores as CSV (columns `x, y` and optionally `radius_um, n_core`).
- Scroll to zoom, middle-drag or Space+drag to pan, **F** to fit the view.
- Ctrl+Z / Ctrl+Y undo and redo; Ctrl+S saves. **Help → Keyboard shortcuts** lists everything.

### Analyse

The buttons at the top right open **Coupling matrix** (Ctrl+K), **Supermodes** (Ctrl+M), **Sweep** (Ctrl+R, geometry mode) and **Propagation** (Ctrl+P). Their settings are saved with the design, so opening a file brings back the same analysis.

Supermodes are numbered M0, M1, … from the highest β, so M0 is the in-phase fundamental. In geometry mode, **Show: Field** draws the real transverse field built from each core's LP01 mode instead of circles.

### Sweep

Choose a parameter (wavelength, core pitch, radius or index of all cores, cladding index), a range and what to plot: the strongest coupling κ, the coupling length π/(2κ), the supermode β or, for wavelength sweeps, the supermode group delays (the differential mode delay). Under **Find a value**, enter a target κ or coupling length; the window finds the parameter value that gives it and **Apply to design** sets it.

In the propagation window, choose the launch condition per core or per supermode, set the length (or press **Auto**), and press **Play** (or Space). **Show power as** switches between curves and a heatmap with one lane per core along z: the darker a lane, the more power that core carries there. An optional logarithmic colour scale (dB below the peak) makes weak power visible.

### Pulses

Switch **Signal** to **Pulse** and set the peak power, the shape (Gaussian or sech), the duration (FWHM) and the group-velocity dispersion β2. In geometry mode, **Coupling dispersion** adds dC/dω from the geometry model, so supermodes travel at different group velocities and a pulse can split between them. The time window is chosen automatically (**Advanced** lets you set it). **Show: Pulses** displays the pulse in every core at the current z; curves and heatmap show pulse energy (pJ) per core.

The model is the coupled nonlinear Schrödinger equation, in the frequency domain

dã/dz = −i (C + C1 Ω + β2/2 Ω²) ã − i γ FFT(|a|² a),

solved with a split-step Fourier method. The linear part works in the supermode basis, where coupling, group delays and β2 are exact; only the dispersion-induced coupling between supermodes (non-identical cores) is split off. The step size adapts to the current peak power and bandwidth, and memory grows only linearly with the number of time samples, so designs with 100 or more cores fit. The tests check the solver against a fundamental soliton, Gaussian dispersive broadening, two-core pulse splitting and a per-frequency exact reference.

Pulse runs and long Kerr runs are calculated in the background: the window stays usable, shows the progress, and **Cancel** stops the run. Editing the design during a run starts a new one.

### Kerr nonlinearity

Tick **Kerr nonlinearity** in the propagation window (off by default) and set the **input power** (W) and the nonlinear coefficient **γ**. Each core then also gains the phase γ|A|² per unit length:

da/dz = −i (C a + γ |a|² a),  with |a|² in watts.

γ is entered in 1/(W·km) in geometry mode (z in metres) and in 1/(W·z unit) in topology mode. The launched field is scaled to the input power, and powers are shown in watts. The equations are solved with a symmetric split-step method that conserves power exactly; the step size follows from the nonlinear phase per step and from how strongly the coupling and Kerr steps interact. The window shows the nonlinear length 1/(γP) and γP/4κ; a value near 1 is the switching power of a two-core coupler.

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
  model.py              design data (cores, couplings, settings), JSON and CSV save/load
  history.py            undo / redo
  lattices.py           lattice generators
  physics.py            core modes and fields, coupling matrix and its dispersion,
                        supermodes, CW propagation (linear and Kerr)
  pulses.py             pulse propagation (coupled nonlinear Schrödinger equations)
  sweeps.py             parameter sweeps and target finding
  plotting.py           shared Matplotlib drawing, colours and field pictures
  ui/
    main_window.py      main window, menus, shortcuts, edit handling
    canvas.py           interactive drawing canvas
    panels.py           properties panel
    dialogs.py          lattice dialog, shortcut list
    core_table.py       core table with CSV import / export
    matrix_window.py    coupling matrix viewer
    supermode_window.py supermode browser
    sweep_window.py     parameter sweeps
    propagation_window.py  CW and pulse propagation, animation
    worker.py           background calculations with progress and cancel
    errors.py           error dialog and log file
    self_test.py        start-up check (--self-test)
    widgets.py, theme.py, analysis.py, selection.py   small helpers
tests/                  pytest suite for the model, lattices, physics, pulses and sweeps
examples/               example designs
tools/make_icon.py      draws the application icon (mcf_builder/ui/icon.png, icon.ico)
.github/workflows/windows-exe.yml   builds the Windows .exe for each release
app.py                  previous single-file version (backup)
```

`model.py`, `lattices.py`, `physics.py`, `pulses.py` and `sweeps.py` contain no GUI code, so they can also be used from scripts or notebooks:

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

- Coupling between higher-order modes (multimode cores)
- Fibre bending and twist

---

## License

MIT Licence
