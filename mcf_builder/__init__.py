"""MCF Builder: interactive design and analysis of coupled multicore fibres.

Package layout
--------------
model.py      Fibre design data (cores, couplings, settings) and JSON save/load
history.py    Undo / redo
lattices.py   Regular core arrangements (hexagonal, square, ring, line)
physics.py    Core modes, coupling matrix, supermodes, propagation (no GUI code)
plotting.py   Shared Matplotlib drawing so every window looks the same
ui/           Tkinter windows and widgets
"""

__version__ = "2.0.0"
