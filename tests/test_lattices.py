import numpy as np
import pytest

from mcf_builder import lattices


@pytest.mark.parametrize("rings, cores, edges", [(0, 1, 0), (1, 7, 12), (2, 19, 42), (3, 37, 90)])
def test_hexagonal_counts(rings, cores, edges):
    lat = lattices.hexagonal(rings, pitch=2.0)
    assert lat.n_cores == cores
    assert len(lat.edges) == edges
    assert np.allclose(lat.positions[0], 0)  # centre core is number 0


def test_square_edges():
    lat = lattices.square(3, 4, pitch=1.0)
    assert lat.n_cores == 12
    assert len(lat.edges) == 3 * 3 + 4 * 2


@pytest.mark.parametrize("n", [3, 4, 8])
def test_ring_neighbour_spacing(n):
    lat = lattices.ring(n, pitch=5.0)
    assert len(lat.edges) == n
    for i, j in lat.edges:
        assert np.hypot(*(lat.positions[i] - lat.positions[j])) == pytest.approx(5.0)


def test_line():
    lat = lattices.line(5, pitch=2.0)
    assert lat.edges == [(0, 1), (1, 2), (2, 3), (3, 4)]
    assert lat.positions[:, 0].mean() == pytest.approx(0)


def test_unknown_lattice():
    with pytest.raises(ValueError):
        lattices.make("pentagonal", 1.0)
