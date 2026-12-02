import numpy as np
import pytest

from mcf_builder.history import History
from mcf_builder.model import TOPOLOGY_PITCH, DesignMode, FiberDesign


def triangle() -> FiberDesign:
    design = FiberDesign()
    for x, y in [(0, 0), (1, 0), (0.5, 0.8)]:
        design.add_core(x, y)
    design.set_coupling(0, 1, 1.0)
    design.set_coupling(2, 1, 0.5)
    design.set_coupling(0, 2, 0.25)
    return design


def test_coupling_keys_are_ordered():
    design = triangle()
    assert design.couplings[(1, 2)] == 0.5
    with pytest.raises(ValueError):
        design.set_coupling(1, 1, 3.0)


def test_remove_core_reindexes_couplings():
    design = triangle()
    design.remove_core(0)
    assert design.n_cores == 2
    assert design.couplings == {(0, 1): 0.5}


def test_json_round_trip(tmp_path):
    design = triangle()
    design.set_mode(DesignMode.GEOMETRY)
    design.cores[1].n_core = 1.452
    path = tmp_path / "design.json"
    design.save(path)
    loaded = FiberDesign.load(path)
    assert loaded == design


def test_newer_file_version_is_rejected():
    with pytest.raises(ValueError):
        FiberDesign.from_dict({"format_version": 999})


def test_mode_switch_rescales_to_new_pitch():
    design = FiberDesign()
    design.add_core(0, 0)
    design.add_core(0.7, 0)
    design.set_mode(DesignMode.GEOMETRY)
    assert design.nearest_neighbour_distance() == pytest.approx(design.geometry.default_pitch_um)
    design.set_mode(DesignMode.TOPOLOGY)
    assert design.nearest_neighbour_distance() == pytest.approx(TOPOLOGY_PITCH)


def test_undo_redo():
    history = History()
    design = FiberDesign()
    history.record(design)
    design.add_core(0, 0)
    previous = history.undo(design)
    assert previous.n_cores == 0
    again = history.redo(previous)
    assert again.n_cores == 1
    assert history.undo(FiberDesign()) is not None
    assert not history.can_undo


def test_analysis_settings_round_trip_and_old_files_load(tmp_path):
    design = triangle()
    design.analysis["propagation"] = {"length": 12.5, "amplitude": [1.0, 0.0, 0.0]}
    path = tmp_path / "design.json"
    design.save(path)
    assert FiberDesign.load(path).analysis == design.analysis
    old = design.to_dict()
    old["format_version"] = 1
    del old["analysis"]
    assert FiberDesign.from_dict(old).analysis == {}


def test_remove_several_cores():
    design = triangle()
    design.remove_cores([2, 0])
    assert design.n_cores == 1 and design.couplings == {}


def test_core_csv_round_trip_and_defaults(tmp_path):
    design = triangle()
    design.cores[1].radius_um = 5.0
    design.cores[2].x = np.float64(0.25)  # values from Matplotlib events are NumPy floats
    path = tmp_path / "cores.csv"
    design.export_cores_csv(path)
    assert design.read_cores_csv(path) == design.cores
    minimal = tmp_path / "minimal.csv"
    minimal.write_text("X,Y\n1,2\n3,4\n", encoding="utf-8")
    cores = design.read_cores_csv(minimal)
    assert [(c.x, c.y) for c in cores] == [(1, 2), (3, 4)]
    assert cores[0].radius_um == design.geometry.default_radius_um
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        design.read_cores_csv(bad)
