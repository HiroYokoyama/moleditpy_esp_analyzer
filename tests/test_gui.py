"""GUI, worker, 3D rendering, CSV export, and project-lifecycle tests."""

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("rdkit")
pv = pytest.importorskip("pyvista")

from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtWidgets import QWidget

import esp_analyzer as plugin
from esp_analyzer import view
from esp_analyzer.gui import (
    CubeExportWorker,
    EspDialog,
    EspWorker,
    export_csv,
    shortened,
)
from esp_analyzer.surface import HARTREE_TO_KCAL
from esp_analyzer.wavefunction import read_wfn

SAMPLES = os.path.join(os.path.dirname(__file__), "sample_outputs")


class FakePlotter:
    def __init__(self):
        self.actors = {}
        self.actor_kwargs = {}
        self.scalar_bars = set()
        self.renders = 0

    def add_mesh(self, mesh, name, scalar_bar_args=None, **kwargs):
        assert mesh.n_points > 0
        self.actors[name] = mesh
        self.actor_kwargs[name] = kwargs
        if scalar_bar_args and "title" in scalar_bar_args:
            self.scalar_bars.add(scalar_bar_args["title"])
        return MagicMock()

    def remove_actor(self, name, render=True):
        self.actors.pop(name, None)

    def remove_scalar_bar(self, title):
        if title not in self.scalar_bars:
            raise KeyError(title)
        self.scalar_bars.remove(title)

    def render(self):
        self.renders += 1


class FakeContext:
    def __init__(self):
        self.plotter = FakePlotter()
        self._current_molecule = None
        self.draw_calls = 0
        self.windows = {}
        self.menus = {}
        self.resets = []
        self.project = None
        self.messages = []
        self.modified = 0
        self.save = None
        self.load = None

    @property
    def current_molecule(self):
        return self._current_molecule

    @current_molecule.setter
    def current_molecule(self, mol):
        self._current_molecule = mol

    def register_document_reset_handler(self, callback):
        self.resets.append(callback)

    def register_save_handler(self, callback):
        self.save = callback

    def register_load_handler(self, callback):
        self.load = callback

    def get_current_file(self):
        return self.project

    def set_current_file(self, path):
        self.project = path

    def show_status_message(self, message, timeout=3000):
        self.messages.append(message)

    def mark_project_modified(self):
        self.modified += 1

    def add_menu_action(self, path, callback):
        self.menus[path] = callback

    def get_window(self, key):
        return self.windows.get(key)

    def register_window(self, key, window):
        self.windows[key] = window

    def get_main_window(self):
        return None

    def draw_molecule_3d(self, mol):
        self.draw_calls += 1
        self.plotter.actors.clear()
        self.plotter.actors["atoms"] = pv.Actor()

    def enter_3d_viewer_mode(self):
        pass

    def reset_3d_camera(self):
        pass


@pytest.fixture
def context(qapp):
    ctx = FakeContext()
    plugin.initialize(ctx)
    yield ctx
    for reset in ctx.resets:
        reset()
    for win in list(ctx.windows.values()):
        try:
            win.deleteLater()
        except RuntimeError:
            pass
    ctx.windows.clear()
    QCoreApplication.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QCoreApplication.processEvents()


def test_menu_registration_and_window_open(context):
    assert "Analysis/Wavefunction/ESP Analyzer..." in context.menus
    window = context.menus["Analysis/Wavefunction/ESP Analyzer..."]()
    assert isinstance(window, EspDialog)
    assert window.isVisible()
    # Reusing the open window returns the same instance
    assert context.menus["Analysis/Wavefunction/ESP Analyzer..."]() is window
    window.close()


def test_full_esp_workflow_and_controls(context, tmp_path):
    window = context.menus["Analysis/Wavefunction/ESP Analyzer..."]()
    wfn_path = os.path.join(SAMPLES, "h2o_631gd.wfn")
    assert window.load_file(wfn_path)
    assert context.current_molecule is not None
    assert context.draw_calls == 1

    # Use coarse spacing for a fast GUI test
    window.spacing_spin.setValue(0.40)
    window.padding_spin.setValue(5.0)
    window.calculate()
    assert window._worker is not None
    window._worker.wait(30_000)
    QCoreApplication.processEvents()

    assert window.result is not None
    assert view.ACTOR_SURFACE in context.plotter.actors
    # The extrema are in the table; their markers are shown on request.
    assert view.ACTOR_MAXIMA not in context.plotter.actors
    assert view.ACTOR_MINIMA not in context.plotter.actors
    window.show_extrema_check.setChecked(True)
    assert view.ACTOR_MAXIMA in context.plotter.actors
    assert view.ACTOR_MINIMA in context.plotter.actors
    # Chemical ESP convention: Max (positive) = blue, Min (negative) = red
    assert context.plotter.actor_kwargs[view.ACTOR_MAXIMA]["color"] == "#1f77b4"
    assert context.plotter.actor_kwargs[view.ACTOR_MINIMA]["color"] == "#d62728"
    assert window.table.rowCount() >= 2
    assert context.modified >= 1

    # Changing a parameter marks the shown result stale and blocks CSV
    # export, but cube export recomputes with current spacing/padding
    # (isovalue is irrelevant to it) and stays available.
    assert window.export_button.isEnabled()
    assert window.export_cube_button.isEnabled()
    window.isovalue_spin.setValue(0.0020)
    assert "stale" in context.messages[-1]
    assert not window.export_button.isEnabled()
    assert window.export_cube_button.isEnabled()
    window.export_results()
    assert window._worker is None
    # Restoring the computed parameters makes the result exportable again
    window.isovalue_spin.setValue(0.0010)
    assert window.export_button.isEnabled()
    assert window.export_cube_button.isEnabled()

    # Switch units to kcal/mol and verify scalar bar updates
    window.units_combo.setCurrentText("kcal/mol")
    assert view.BAR_TITLE_KCAL in context.plotter.scalar_bars

    # Switch range modes and verify Manual limits convert on unit switch
    window.range_combo.setCurrentText("Min-Max")
    assert not window.min_spin.isEnabled()
    window.range_combo.setCurrentText("Manual")
    assert window.min_spin.isEnabled()
    window.min_spin.setValue(-30.0)
    window.max_spin.setValue(30.0)
    window.units_combo.setCurrentText("a.u.")
    assert window.min_spin.value() == pytest.approx(-30.0 / HARTREE_TO_KCAL, abs=1e-4)
    assert window.max_spin.value() == pytest.approx(30.0 / HARTREE_TO_KCAL, abs=1e-4)
    window.units_combo.setCurrentText("kcal/mol")
    assert window.min_spin.value() == pytest.approx(-30.0, abs=0.1)
    assert window.max_spin.value() == pytest.approx(30.0, abs=0.1)

    # Manual range min >= max stays non-degenerate for PyVista clim
    window.min_spin.setValue(25.0)
    window.max_spin.setValue(10.0)
    clim = context.plotter.actor_kwargs[view.ACTOR_SURFACE]["clim"]
    assert clim[0] < clim[1]

    # Toggle surface and extrema visibility
    window.show_surface_check.setChecked(False)
    assert view.ACTOR_SURFACE not in context.plotter.actors
    window.show_extrema_check.setChecked(False)
    assert view.ACTOR_MAXIMA not in context.plotter.actors
    assert view.ACTOR_MINIMA not in context.plotter.actors

    # CSV export
    csv_path = tmp_path / "esp_h2o.csv"
    export_csv(
        str(csv_path),
        window.result["stats"],
        window.result["extrema"],
        "h2o_631gd.wfn",
    )
    text = csv_path.read_text(encoding="utf-8")
    assert "Surface Area" in text
    assert "V_min" in text
    assert "Surface Extrema" in text

    # Project save & restore
    saved = context.save()
    assert saved["wfn"] == wfn_path
    assert saved["units"] == "kcal/mol"

    window.close()
    assert view.ACTOR_SURFACE not in context.plotter.actors

    # Restore via dialog.restore
    window2 = context.menus["Analysis/Wavefunction/ESP Analyzer..."]()
    window2.restore(wfn_path, saved)
    assert window2.units_combo.currentText() == "kcal/mol"
    assert window2.wfn is not None
    window2.close()


def test_shortened_helper():
    assert shortened("short.wfn") == "short.wfn"
    long_name = "a" * 80 + ".wfn"
    assert len(shortened(long_name, length=30)) <= 30


def test_worker_cancellation_and_restore_safety(context):
    window = context.menus["Analysis/Wavefunction/ESP Analyzer..."]()
    wfn_path = os.path.join(SAMPLES, "h2o_631gd.wfn")
    assert window.load_file(wfn_path)
    window.spacing_spin.setValue(0.35)
    window.calculate()
    assert window._worker is not None
    # Direct export calls while busy must neither export nor cancel the worker
    worker = window._worker
    window.export_results()
    window.export_cube()
    assert window._worker is worker
    assert not worker.isInterruptionRequested()
    window._cancel_worker()
    QCoreApplication.processEvents()
    assert window._worker is None
    assert window.calculate_button.isEnabled()
    assert window.result is None

    # restore() tolerates malformed numeric fields and cancels cleanly
    window.restore(wfn_path, {"isovalue": "bad", "units": "kcal/mol"})
    assert window.units_combo.currentText() == "kcal/mol"
    assert window.wfn is not None

    # Null plotter calls do not raise
    view.draw_esp_surface(None, pv.Sphere(), [0.0], (-1.0, 1.0))
    view.draw_extrema_markers(None, [])
    window.close()


def test_gui_cube_export(context, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    window = context.menus["Analysis/Wavefunction/ESP Analyzer..."]()
    wfn_path = os.path.join(SAMPLES, "h2o_631gd.wfn")
    assert window.load_file(wfn_path)
    assert window.export_cube_button.isEnabled()

    out_cube = tmp_path / "h2o_gui.cube"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_a, **_kw: (str(out_cube), "ESP Cube (*.cube)"),
    )
    window.spacing_spin.setValue(1.00)
    window.padding_spin.setValue(2.0)
    window.export_cube()
    assert window._worker is not None
    window._worker.wait(30_000)
    QCoreApplication.processEvents()
    assert out_cube.is_file()
    assert f"Wrote {out_cube}" in context.messages
    window.close()


def test_escape_reject_clears_actors_and_stops_worker(context):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication

    window = context.menus["Analysis/Wavefunction/ESP Analyzer..."]()
    wfn_path = os.path.join(SAMPLES, "h2o_631gd.wfn")
    assert window.load_file(wfn_path)
    window.spacing_spin.setValue(0.45)
    window.padding_spin.setValue(4.0)
    window.calculate()
    window._worker.wait(30_000)
    QCoreApplication.processEvents()
    assert view.ACTOR_SURFACE in context.plotter.actors

    # Pressing Escape triggers reject() -> closeEvent(), hiding window and clearing actors
    ev = QKeyEvent(
        QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier
    )
    QApplication.sendEvent(window, ev)
    assert not window.isVisible()
    assert view.ACTOR_SURFACE not in context.plotter.actors
    assert view.ACTOR_MAXIMA not in context.plotter.actors
    assert view.ACTOR_MINIMA not in context.plotter.actors

    # Direct reject() while a worker is running stops the worker and hides the dialog
    window2 = context.menus["Analysis/Wavefunction/ESP Analyzer..."]()
    assert window2.load_file(wfn_path)
    window2.spacing_spin.setValue(0.35)
    window2.calculate()
    assert window2._worker is not None
    window2.reject()
    QCoreApplication.processEvents()
    assert not window2.isVisible()
    assert window2._worker is None


def test_open_window_recovers_after_cpp_deletion(context):
    class DeletedWindow:
        def isVisible(self):
            raise RuntimeError("Internal C++ object already deleted.")

        def deleteLater(self):
            raise RuntimeError("Internal C++ object already deleted.")

    # Deleted window whose isVisible() raises RuntimeError
    context.register_window(plugin.WINDOW_ID, DeletedWindow())
    window = plugin._open_window(context)
    assert isinstance(window, EspDialog)
    assert window.isVisible()
    window.close()

    # Hidden window whose deleteLater() raises RuntimeError
    class DyingHiddenWindow:
        def isVisible(self):
            return False

        def deleteLater(self):
            raise RuntimeError("Internal C++ object already deleted.")

    context.register_window(plugin.WINDOW_ID, DyingHiddenWindow())
    window2 = plugin._open_window(context)
    assert isinstance(window2, EspDialog)
    assert window2.isVisible()
    window2.close()


def test_build_molecule_deuterium_and_tritium():
    from esp_analyzer.gui import build_molecule
    from esp_analyzer.wavefunction import BOHR_TO_ANGSTROM, Wavefunction

    coords_bohr = [
        [0.0, 0.0, 0.0],
        [0.757 / BOHR_TO_ANGSTROM, 0.586 / BOHR_TO_ANGSTROM, 0.0],
        [-0.757 / BOHR_TO_ANGSTROM, 0.586 / BOHR_TO_ANGSTROM, 0.0],
    ]
    wfn = Wavefunction(
        symbols=["O", "D", "T"],
        coords=coords_bohr,
        charges=[8.0, 1.0, 1.0],
        centers=[0],
        types=[1],
        exponents=[0.5],
        coefficients=[[0.7]],
        occ=[2.0],
    )
    mol = build_molecule(wfn)
    atoms = list(mol.GetAtoms())
    assert [a.GetAtomicNum() for a in atoms] == [8, 1, 1]
    assert [a.GetIsotope() for a in atoms] == [0, 2, 3]
    assert mol.GetNumBonds() == 2


def test_export_cube_aborts_if_closed_during_dialog(context, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    window = context.menus["Analysis/Wavefunction/ESP Analyzer..."]()
    wfn_path = os.path.join(SAMPLES, "h2o_631gd.wfn")
    assert window.load_file(wfn_path)
    out_cube = tmp_path / "should_not_exist.cube"

    def _close_and_return(*_a, **_kw):
        window.close()
        return (str(out_cube), "ESP Cube (*.cube)")

    monkeypatch.setattr(QFileDialog, "getSaveFileName", _close_and_return)
    window.export_cube()
    assert window._worker is None
    assert not out_cube.exists()


def test_worker_delete_later_and_single_redraw_render(context, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    from esp_analyzer.gui import CubeExportWorker, EspWorker

    window = context.menus["Analysis/Wavefunction/ESP Analyzer..."]()
    wfn_path = os.path.join(SAMPLES, "h2o_631gd.wfn")
    assert window.load_file(wfn_path)
    window.spacing_spin.setValue(0.45)
    window.padding_spin.setValue(4.0)
    window.calculate()
    window._worker.wait(30_000)
    QCoreApplication.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QCoreApplication.processEvents()
    assert window._worker is None
    assert window.findChildren(EspWorker) == []

    # Single plotter.render() per _redraw() call
    before_renders = context.plotter.renders
    window._redraw()
    assert context.plotter.renders - before_renders == 1

    # CubeExportWorker is also cleaned up via deleteLater
    out_cube = tmp_path / "cleanup.cube"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_a, **_kw: (str(out_cube), "ESP Cube (*.cube)"),
    )
    window.spacing_spin.setValue(1.0)
    window.padding_spin.setValue(2.0)
    window.export_cube()
    window._worker.wait(30_000)
    QCoreApplication.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QCoreApplication.processEvents()
    assert window._worker is None
    assert window.findChildren(CubeExportWorker) == []

    # Nested _updating_range guard in restore() leaves flag clean and doesn't break redraw
    window.restore(wfn_path, {"units": "kcal/mol", "cmap": "viridis", "opacity": 0.7})
    assert window._updating_range is False
    assert window.units_combo.currentText() == "kcal/mol"
    assert window.cmap_combo.currentText() == "viridis"
    window.close()


def test_state_for_project_empty_when_closed_and_close_survives_dead_plotter(context):
    window = context.menus["Analysis/Wavefunction/ESP Analyzer..."]()
    wfn_path = os.path.join(SAMPLES, "h2o_631gd.wfn")
    assert window.load_file(wfn_path)
    # Visible dialog saves project state
    assert window.state_for_project().get("wfn") == wfn_path
    assert context.save().get("wfn") == wfn_path

    # Closing the dialog clears zombie project state
    window.close()
    assert window.state_for_project() == {}
    assert context.save() == {}

    # Closing when the plotter has already been torn down does not raise RuntimeError
    window2 = context.menus["Analysis/Wavefunction/ESP Analyzer..."]()
    assert window2.load_file(wfn_path)

    class DeadPlotter:
        def remove_actor(self, *_a, **_kw):
            raise RuntimeError("Internal C++ object already deleted.")

        def remove_scalar_bar(self, *_a, **_kw):
            raise RuntimeError("Internal C++ object already deleted.")

        def render(self):
            raise RuntimeError("Internal C++ object already deleted.")

    context.plotter = DeadPlotter()
    window2.close()
    assert not window2.isVisible()


def test_host_knows_that_bond_orders_are_unknown(context, monkeypatch):
    """Bonds come from the distances: the host must not offer to optimize them."""
    context.menus["Analysis/Wavefunction/ESP Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    host = MagicMock(is_xyz_derived=False)
    monkeypatch.setattr(context, "get_main_window", lambda: host)
    window.load_file(os.path.join(SAMPLES, "benzene.wfn"))
    assert host.is_xyz_derived is True
    mol = context.current_molecule
    assert mol.GetIntProp("_xyz_skip_checks") == 1
    assert sum(atom.GetTotalNumHs() for atom in mol.GetAtoms()) == 0
    assert mol.GetRingInfo().NumRings() == 1


def test_build_molecule_bsse_ghost_atoms_unbonded():
    """Zero-charge BSSE element-labeled ghost atoms become Z=0 with no spurious bonds."""
    from esp_analyzer.gui import build_molecule
    from esp_analyzer.wavefunction import BOHR_TO_ANGSTROM, Wavefunction

    coords_bohr = [
        [0.0, 0.0, 0.0],
        [0.757 / BOHR_TO_ANGSTROM, 0.586 / BOHR_TO_ANGSTROM, 0.0],
        [-0.757 / BOHR_TO_ANGSTROM, 0.586 / BOHR_TO_ANGSTROM, 0.0],
        [0.0, 0.8 / BOHR_TO_ANGSTROM, 0.0],  # close to O/H, would bond if treated as C
    ]
    wfn = Wavefunction(
        symbols=["O", "H", "H", "C"],
        coords=coords_bohr,
        charges=[8.0, 1.0, 1.0, 0.0],
        centers=[0],
        types=[1],
        exponents=[0.5],
        coefficients=[[0.7]],
        occ=[2.0],
    )
    mol = build_molecule(wfn)
    atoms = list(mol.GetAtoms())
    assert [a.GetAtomicNum() for a in atoms] == [8, 1, 1, 0]
    assert atoms[3].GetDegree() == 0
    assert mol.GetNumBonds() == 2


def test_restore_failed_load_preserves_state_and_rejects_nonfinite(
    context, tmp_path, monkeypatch
):
    """restore() keeps previous state consistent if load_file() fails and ignores NaN/inf."""
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "warning", lambda *_a, **_kw: None)
    window = context.menus["Analysis/Wavefunction/ESP Analyzer..."]()
    wfn_path = os.path.join(SAMPLES, "h2o_631gd.wfn")
    assert window.load_file(wfn_path)
    window.spacing_spin.setValue(0.45)
    window.padding_spin.setValue(4.0)
    window.calculate()
    window._worker.wait(30_000)
    QCoreApplication.processEvents()

    prev_result = window.result
    prev_rows = window.table.rowCount()
    assert prev_result is not None and prev_rows > 0
    assert window.export_button.isEnabled()

    corrupt = tmp_path / "corrupt.wfn"
    corrupt.write_text("not a valid wfn file\n", encoding="utf-8")
    assert (
        window.restore(str(corrupt), {"isovalue": 0.05, "units": "kcal/mol"}) is False
    )
    # Previous state must remain intact (no zombie UI/3D with result=None)
    assert window.result is prev_result
    assert window.path == wfn_path
    assert window.table.rowCount() == prev_rows
    assert window.export_button.isEnabled()
    assert view.ACTOR_SURFACE in context.plotter.actors
    assert window.isovalue_spin.value() == pytest.approx(0.0010)
    assert window.units_combo.currentText() == "a.u."

    # Non-finite values must not clamp spinboxes to extremes
    assert (
        window.restore(
            wfn_path,
            {
                "isovalue": float("nan"),
                "spacing": float("inf"),
                "padding": float("-inf"),
                "opacity": float("nan"),
            },
        )
        is True
    )
    assert window.isovalue_spin.value() == pytest.approx(0.0010)
    assert window.spacing_spin.value() == pytest.approx(0.45)
    assert window.padding_spin.value() == pytest.approx(4.0)
    assert window.opacity_spin.value() == pytest.approx(0.85)
    window.close()


def test_progress_dialog_no_autoclose_and_no_leak(context):
    """QProgressDialog stays open across 100% stage boundaries and is deleted on close."""
    from PySide6.QtWidgets import QProgressDialog

    window = context.menus["Analysis/Wavefunction/ESP Analyzer..."]()
    wfn_path = os.path.join(SAMPLES, "h2o_631gd.wfn")
    assert window.load_file(wfn_path)
    window.spacing_spin.setValue(0.45)
    window.padding_spin.setValue(4.0)

    # Check flags and mid-stage 100% behavior directly
    window._show_progress("Stage 1...")
    dlg = window._progress
    assert dlg is not None
    assert dlg.autoClose() is False
    assert dlg.autoReset() is False
    dlg.show()
    assert dlg.isVisible()
    dlg.setValue(100)
    assert dlg.isVisible()
    window._close_progress()
    QCoreApplication.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QCoreApplication.processEvents()
    assert window.findChildren(QProgressDialog) == []

    # Repeated calculation runs must not accumulate QProgressDialog children
    for _ in range(2):
        window.calculate()
        window._worker.wait(30_000)
        QCoreApplication.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        QCoreApplication.processEvents()
        assert window.findChildren(QProgressDialog) == []
    window.close()


def test_export_reentrancy_and_stale_during_file_dialog(context, tmp_path, monkeypatch):
    """Re-entrant export calls or stale changes during QFileDialog do not write/spawn."""
    from PySide6.QtWidgets import QFileDialog

    window = context.menus["Analysis/Wavefunction/ESP Analyzer..."]()
    wfn_path = os.path.join(SAMPLES, "h2o_631gd.wfn")
    assert window.load_file(wfn_path)
    window.spacing_spin.setValue(0.45)
    window.padding_spin.setValue(4.0)
    window.calculate()
    window._worker.wait(30_000)
    QCoreApplication.processEvents()

    csv_out = tmp_path / "stale_export.csv"
    calls = {"csv": 0}

    def _dialog_makes_stale(*_a, **_kw):
        calls["csv"] += 1
        # Re-entrant call while dialog is open must be ignored
        window.export_results()
        window.export_cube()
        # Mutate parameter so shown result becomes stale before dialog returns
        window.isovalue_spin.setValue(0.0020)
        return (str(csv_out), "CSV files (*.csv)")

    monkeypatch.setattr(QFileDialog, "getSaveFileName", _dialog_makes_stale)
    window.export_results()
    assert calls["csv"] == 1
    assert not csv_out.exists()
    assert window._worker is None

    # Re-entrant cube export while dialog is open must also be ignored
    cube_out = tmp_path / "reentrant.cube"
    calls["cube"] = 0

    def _dialog_cube_reentrant(*_a, **_kw):
        calls["cube"] += 1
        window.export_cube()
        return ("", "")

    monkeypatch.setattr(QFileDialog, "getSaveFileName", _dialog_cube_reentrant)
    window.export_cube()
    assert calls["cube"] == 1
    assert not cube_out.exists()
    assert window._worker is None
    window.close()


def _calculated_water(context):
    window = context.menus["Analysis/Wavefunction/ESP Analyzer..."]()
    assert window.load_file(os.path.join(SAMPLES, "h2o_631gd.wfn"))
    window.spacing_spin.setValue(0.45)
    window.padding_spin.setValue(4.0)
    window.calculate()
    window._worker.wait(30_000)
    QCoreApplication.processEvents()
    assert view.ACTOR_SURFACE in context.plotter.actors
    return window


def _benzene():
    from esp_analyzer.gui import build_molecule
    from esp_analyzer.wavefunction import read_wfn

    return build_molecule(read_wfn(os.path.join(SAMPLES, "benzene.wfn")))


def test_overlay_returns_after_host_redraw(context):
    """MoleditPy clears the 3D view when, for example, the style changes."""
    window = _calculated_water(context)
    window.show_extrema_check.setChecked(True)
    context.draw_molecule_3d(context.current_molecule)
    assert view.ACTOR_SURFACE not in context.plotter.actors
    assert window.timer.isActive()
    window.follow_host()
    assert {view.ACTOR_SURFACE, view.ACTOR_MAXIMA, view.ACTOR_MINIMA} <= set(
        context.plotter.actors
    )
    renders = context.plotter.renders
    window.follow_host()
    assert context.plotter.renders == renders
    window.close()
    assert not window.timer.isActive()


def _moved(mol, shift):
    """Copy of *mol* with its last atom moved by *shift* Angstrom."""
    from rdkit import Chem

    mol = Chem.Mol(mol)
    conformer = mol.GetConformer()
    last = mol.GetNumAtoms() - 1
    position = conformer.GetAtomPosition(last)
    position.x += shift
    conformer.SetAtomPosition(last, position)
    return mol


@pytest.mark.parametrize("change", ["atom moved", "other molecule"])
def test_result_is_hidden_while_the_molecule_differs(context, change):
    window = _calculated_water(context)
    result, original = window.result, context.current_molecule
    changed = _benzene() if change == "other molecule" else _moved(original, 0.3)
    context.current_molecule = changed
    context.draw_molecule_3d(changed)
    window.opacity_spin.setValue(0.5)
    assert view.ACTOR_SURFACE not in context.plotter.actors
    assert context.save() == {}
    window.follow_host()
    assert "Hidden" in window.summary_label.text()
    assert view.ACTOR_SURFACE not in context.plotter.actors
    assert not window.calculate_button.isEnabled()
    assert not window.export_cube_button.isEnabled()

    context.current_molecule = original  # Undo
    context.draw_molecule_3d(original)
    window.follow_host()
    assert window.result is result
    assert view.ACTOR_SURFACE in context.plotter.actors
    assert "Hidden" not in window.summary_label.text()
    assert window.calculate_button.isEnabled()


def test_restore_refuses_file_of_another_molecule(context):
    window = context.menus["Analysis/Wavefunction/ESP Analyzer..."]()
    context.current_molecule = project = _benzene()
    assert window.restore(os.path.join(SAMPLES, "h2o_631gd.wfn"), {}) is False
    assert window.wfn is None
    assert "does not match" in context.messages[-1]
    assert window.restore(os.path.join(SAMPLES, "benzene.wfn"), {}) is True
    assert context.current_molecule is project


def test_loading_a_file_asks_about_unsaved_changes(context, monkeypatch):
    window = context.menus["Analysis/Wavefunction/ESP Analyzer..."]()
    host = MagicMock(is_xyz_derived=False)
    monkeypatch.setattr(context, "get_main_window", lambda: host)
    host.edit_actions_manager.clear_all.side_effect = lambda **_kw: [
        reset() for reset in context.resets
    ]
    context.current_molecule = drawn = _benzene()

    host.state_manager.check_unsaved_changes.return_value = False
    assert window.load_file(os.path.join(SAMPLES, "h2o_631gd.wfn")) is False
    assert context.current_molecule is drawn
    host.edit_actions_manager.clear_all.assert_not_called()

    # The file of the molecule already shown replaces nothing, so nothing is asked.
    host.state_manager.check_unsaved_changes.reset_mock()
    assert window.load_file(os.path.join(SAMPLES, "benzene.wfn"))
    host.state_manager.check_unsaved_changes.assert_not_called()
    assert context.current_molecule is drawn

    host.state_manager.check_unsaved_changes.return_value = True
    assert window.load_file(os.path.join(SAMPLES, "h2o_631gd.wfn"))
    host.edit_actions_manager.clear_all.assert_called_once_with(skip_check=True)
    assert window.isVisible()
    assert context.current_molecule.GetNumAtoms() == 3


def test_rewritten_file_is_read_again(context, tmp_path, monkeypatch):
    """A new calculation must not use the old content of a rewritten file."""
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    with open(os.path.join(SAMPLES, "h2o_631gd.wfn"), encoding="utf-8") as handle:
        text = handle.read()
    path = tmp_path / "water.wfn"
    path.write_text(text, encoding="utf-8")
    window = context.menus["Analysis/Wavefunction/ESP Analyzer..."]()
    assert window.load_file(str(path))
    window.spacing_spin.setValue(0.8)
    first = window.wfn

    def calculate():
        window.calculate()
        window._worker.wait(30_000)
        QCoreApplication.processEvents()

    calculate()
    assert window.wfn is first

    path.write_text("rewritten " + text, encoding="utf-8")
    calculate()
    assert window.wfn is not first
    assert window.wfn.title.startswith("rewritten")
    assert window.result is not None
    assert any("read again" in message for message in context.messages)

    # Cube export recomputes from the wavefunction, so it has to notice as well.
    second = window.wfn
    path.write_text("again " + text, encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_kw: ("", ""))
    window.export_cube()
    assert window.wfn is not second

    # An unreadable new content leaves no result of the old one.
    monkeypatch.setattr(QMessageBox, "warning", lambda *_a, **_kw: None)
    path.write_text("not a wavefunction", encoding="utf-8")
    window.calculate()
    assert window._worker is None
    assert window.wfn is None
    assert window.result is None
    assert not window.export_button.isEnabled()


def test_project_keeps_color_range_and_checkboxes(context):
    path = os.path.join(SAMPLES, "h2o_631gd.wfn")
    first = EspDialog(context)
    first.show()
    assert first.load_file(path)
    first.units_combo.setCurrentText("kcal/mol")
    first.range_combo.setCurrentText("Manual")
    first.min_spin.setValue(-20.0)
    first.max_spin.setValue(30.0)
    first.show_extrema_check.setChecked(True)
    state = json.loads(json.dumps(first.state_for_project()))
    first.close()

    second = EspDialog(context)
    second.show()
    assert second.restore(path, state)
    assert second.range_combo.currentText() == "Manual"
    assert (second.min_spin.value(), second.max_spin.value()) == (-20.0, 30.0)
    assert second.min_spin.isEnabled() and second.max_spin.isEnabled()
    assert second.show_surface_check.isChecked()
    assert second.show_extrema_check.isChecked()
    second.close()

    # Projects of older versions, and unusable values, keep the defaults.
    third = EspDialog(context)
    third.show()
    bad = {"range": "Other", "range_min": "x", "show_surface": 0}
    for old in ({"wfn": path, "units": "a.u."}, bad):
        assert third.restore(path, old)
        assert third.range_combo.currentText() == "Symmetric"
        assert not third.min_spin.isEnabled()
        assert third.show_surface_check.isChecked()
        assert not third.show_extrema_check.isChecked()
    third.close()


def test_summary_warns_about_missing_electrons(context, tmp_path):
    with open(os.path.join(SAMPLES, "h2o_631gd.wfn"), encoding="utf-8") as handle:
        head, tail = handle.read().rsplit("2.00000000", 1)
    path = tmp_path / "part.wfn"
    path.write_text(head + "1.46997463" + tail, encoding="utf-8")
    window = EspDialog(context)
    window.show()
    assert window.load_file(str(path))
    assert "9.47 electrons, not a whole number" in window.summary_label.text()
    window.spacing_spin.setValue(0.6)
    window.calculate()
    assert window._worker.wait(30000)
    QCoreApplication.processEvents()
    assert "Area" in window.summary_label.text()
    assert "9.47 electrons, not a whole number" in window.summary_label.text()
    window.close()


def _cancel_midway(worker, stage):
    """Run *worker*, cancel it at its first step in *stage*; the later percentages."""
    later = []

    def on_progress(text, percent):
        if worker._stopped():
            later.append(percent)
        elif stage in text and percent > 0:
            worker.requestInterruption()

    finished = []
    worker.progress.connect(on_progress, Qt.ConnectionType.DirectConnection)
    worker.succeeded.connect(finished.append, Qt.ConnectionType.DirectConnection)
    worker.start()
    assert worker.wait(60000)
    assert worker._stopped(), "the stage was never reached"
    assert finished == []
    return later


def test_cancel_stops_the_evaluation_of_the_potential(qapp):
    wfn = read_wfn(os.path.join(SAMPLES, "benzene.wfn"))
    worker = EspWorker(wfn, 0.001, 0.6, 6.0)
    assert _cancel_midway(worker, "Evaluating electrostatic potential") == []


@pytest.mark.parametrize("kind", ["esp", "density"])
def test_cancelled_cube_worker_keeps_the_old_file(qapp, tmp_path, kind):
    wfn = read_wfn(os.path.join(SAMPLES, "benzene.wfn"))
    path = tmp_path / "old.cube"
    path.write_text("old", encoding="utf-8")
    worker = CubeExportWorker(str(path), wfn, 1.0, 5.0, kind)
    assert _cancel_midway(worker, "Exporting") == []
    assert path.read_text(encoding="utf-8") == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["old.cube"]


MENU = "Analysis/Wavefunction/ESP Analyzer..."


def _two_files(tmp_path):
    """Two wavefunction files with the same nuclei."""
    with open(os.path.join(SAMPLES, "h2o_631gd.wfn"), encoding="utf-8") as handle:
        text = handle.read()
    paths = [str(tmp_path / name) for name in ("neutral.wfn", "other.wfn")]
    for path in paths:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
    return paths


def _calculate(window, spacing=0.45, padding=4.0):
    window.spacing_spin.setValue(spacing)
    window.padding_spin.setValue(padding)
    window.calculate()
    assert window._worker.wait(30_000)
    QCoreApplication.processEvents()
    assert window.result is not None


def test_newer_file_with_the_same_nuclei(context, tmp_path):
    """Its document must not show the surface of the old file; the menu loads it."""
    first, second = _two_files(tmp_path)
    window = context.menus[MENU]()
    assert window.load_file(first)
    assert context.get_current_file() == first
    _calculate(window)
    result = window.result

    context.project = str(tmp_path / "work.pmeprj")  # saved as a project
    window.follow_host()
    assert view.ACTOR_SURFACE in context.plotter.actors
    assert context.save()["wfn"] == first

    context.project = second
    window.follow_host()
    assert view.ACTOR_SURFACE not in context.plotter.actors
    assert "belongs to neutral.wfn, but other.wfn is open" in (
        window.summary_label.text()
    )
    assert window.result is result
    assert context.save() == {}
    assert not window.calculate_button.isEnabled()

    context.project = str(tmp_path / "work.pmeprj")  # still the document of other.wfn
    window.follow_host()
    assert view.ACTOR_SURFACE not in context.plotter.actors

    assert context.menus[MENU]() is window
    assert window.path == second
    assert window.result is None
    assert "Hidden" not in window.summary_label.text()


def test_file_opened_in_the_window_names_the_document(context, tmp_path):
    first, second = _two_files(tmp_path)
    context.project = first
    window = context.menus[MENU]()
    assert window.path == first
    assert window.load_file(second)  # the Open button
    assert context.get_current_file() == second
    window.follow_host()
    assert "Hidden" not in window.summary_label.text()
    context.menus[MENU]()
    assert window.path == second

    context.project = project = str(tmp_path / "work.pmeprj")
    assert window.load_file(first)
    assert context.get_current_file() == project


class HostStandIn(QWidget):
    """The undo history and state of the real MoleditPy, on a minimal window."""

    def __init__(self, context, qapp):
        from moleditpy.core.molecular_data import MolecularData
        from moleditpy.ui.app_state import StateManager
        from moleditpy.ui.edit_actions_logic import EditActionsManager

        super().__init__()
        self.__dict__["_parts"] = MagicMock()
        self.is_restoring_state = False
        self.initialization_complete = True
        self.context = context
        self.state_manager = StateManager(self)
        self.state_manager.data = MolecularData()
        self.edit_actions_manager = EditActionsManager(self)
        self.is_xyz_derived = False
        self.view_3d_manager = MagicMock()
        self.view_3d_manager.atom_positions_3d = None
        self.view_3d_manager.current_mol = None
        self.edit_3d_manager = MagicMock(constraints_3d=[])

    def __getattr__(self, name):
        return getattr(self.__dict__["_parts"], name)

    def set_has_unsaved_changes(self, value):
        self.state_manager.has_unsaved_changes = value


@pytest.fixture
def host(context, qapp, monkeypatch):
    from pathlib import Path

    beside = Path(__file__).resolve().parents[2] / "python_molecular_editor"
    monkeypatch.syspath_prepend(str(beside / "moleditpy" / "src"))
    pytest.importorskip("moleditpy.ui.edit_actions_logic")
    host = HostStandIn(context, qapp)
    monkeypatch.setattr(context, "get_main_window", lambda: host)

    def set_molecule(self, mol):
        self._current_molecule = host.view_3d_manager.current_mol = mol

    monkeypatch.setattr(
        FakeContext,
        "current_molecule",
        property(lambda self: self._current_molecule, set_molecule),
    )

    def clear_all(skip_check=False):
        context.current_molecule = None
        context.project = None
        edits = host.edit_actions_manager
        edits.undo_stack.clear()
        edits.redo_stack.clear()
        edits.push_undo_state()
        host.set_has_unsaved_changes(False)

    monkeypatch.setattr(host.edit_actions_manager, "clear_all", clear_all)
    return host


def _atoms_in(state):
    from rdkit import Chem

    return Chem.Mol(state["mol_3d"]).GetNumAtoms() if state.get("mol_3d") else 0


def test_undo_returns_to_the_loaded_molecule(context, host):
    window = context.menus[MENU]()
    edits = host.edit_actions_manager
    edits.push_undo_state()  # the empty document, without changes after the start
    host.set_has_unsaved_changes(False)
    assert window.load_file(os.path.join(SAMPLES, "h2o_631gd.wfn"))
    assert not host.state_manager.has_unsaved_changes
    assert [_atoms_in(state) for state in edits.undo_stack] == [3]

    context.current_molecule = _moved(context.current_molecule, 0.3)
    edits.push_undo_state()
    assert [_atoms_in(state) for state in edits.undo_stack] == [3, 3]


def test_first_undo_state_of_a_file_opened_by_moleditpy(context, host):
    path = os.path.join(SAMPLES, "h2o_631gd.wfn")
    from esp_analyzer.gui import build_molecule

    edits = host.edit_actions_manager
    edits.push_undo_state()  # the empty document
    context.current_molecule = build_molecule(read_wfn(path))
    context.project = path
    host.set_has_unsaved_changes(False)
    window = context.menus[MENU]()
    assert window.path == path
    assert [_atoms_in(state) for state in edits.undo_stack] == [3]
    assert not host.state_manager.has_unsaved_changes

    # Steps of the user are kept.
    edits.undo_stack.append(edits.undo_stack[-1])
    assert window.load_file(path)
    assert len(edits.undo_stack) == 2


def test_overlay_beside_that_of_another_analyzer(context):
    window = _calculated_water(context)
    context.plotter.actors["nci_surface"] = pv.Actor()
    renders = context.plotter.renders
    for _ in range(3):
        context.plotter.actors["nci_surface"] = pv.Actor()  # drawn again by the other
        window.follow_host()
    assert context.plotter.renders == renders


def _late(context, monkeypatch, state, project):
    """Load the plugin's part of *project*, with the timer replaced by a direct call."""
    from PySide6.QtCore import QTimer

    monkeypatch.setattr(QTimer, "singleShot", lambda _ms, call: call())
    context.project = str(project)
    context.load(state)


def test_unread_project_entry_is_saved_again(context, tmp_path, monkeypatch):
    state = {"wfn": "C:/gone/h2o.wfn", "isovalue": 0.002, "units": "kcal/mol"}
    context.current_molecule = _benzene()
    _late(context, monkeypatch, state, tmp_path / "work.pmeprj")
    assert "h2o.wfn was not found" in context.messages[-1]
    assert context.save() == state
    for reset in context.resets:  # File > New
        reset()
    assert context.save() == {}


def test_copied_project_uses_its_own_file(context, tmp_path, monkeypatch):
    first, _ = _two_files(tmp_path)
    copy = tmp_path / "copy"
    copy.mkdir()
    (copy / "neutral.wfn").write_bytes((tmp_path / "neutral.wfn").read_bytes())
    from esp_analyzer.gui import build_molecule

    context.current_molecule = build_molecule(read_wfn(first))
    _late(context, monkeypatch, {"wfn": first}, copy / "work.pmeprj")
    window = context.windows[plugin.WINDOW_ID]
    assert os.path.samefile(window.path, copy / "neutral.wfn")
    assert context.modified == 0  # opening a project does not change it


def test_file_of_another_molecule_beside_the_project(context, tmp_path, monkeypatch):
    """The stored path is used if the file beside the project does not fit."""
    first, _ = _two_files(tmp_path)
    copy = tmp_path / "copy"
    copy.mkdir()
    with open(os.path.join(SAMPLES, "benzene.wfn"), "rb") as handle:
        (copy / "neutral.wfn").write_bytes(handle.read())
    from esp_analyzer.gui import build_molecule

    context.current_molecule = build_molecule(read_wfn(first))
    _late(context, monkeypatch, {"wfn": first}, copy / "work.pmeprj")
    assert os.path.samefile(context.windows[plugin.WINDOW_ID].path, first)


def test_display_options_mark_the_project_as_modified(context):
    window = _calculated_water(context)
    for change in (
        lambda: window.opacity_spin.setValue(0.4),
        lambda: window.cmap_combo.setCurrentText("viridis"),
        lambda: window.units_combo.setCurrentText("kcal/mol"),
        lambda: window.show_extrema_check.setChecked(True),
        lambda: window.range_combo.setCurrentText("Manual"),
        lambda: window.min_spin.setValue(-7.0),
        lambda: window.isovalue_spin.setValue(0.002),
    ):
        before = context.modified
        change()
        assert context.modified == before + 1
    state = window.state_for_project()
    before = context.modified
    assert window.restore(window.path, state)
    assert context.modified == before


def test_summary_and_csv_name_the_parameters(context, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    window = context.menus[MENU]()
    assert window.load_file(os.path.join(SAMPLES, "h2o_631gd.wfn"))
    window.isovalue_spin.setValue(0.002)
    _calculate(window)
    line = "ρ = 0.002 a.u., spacing 0.45 Bohr, padding 4 Bohr"
    assert line in window.summary_label.text()
    out = tmp_path / "out.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a: (str(out), ""))
    window.export_results()
    text = out.read_text(encoding="utf-8")
    assert "Isovalue (rho),0.002,a.u." in text
    assert "Grid spacing,0.45,Bohr" in text
    assert "Padding,4,Bohr" in text
    assert f"Plugin version,{plugin.PLUGIN_VERSION}," in text

    window.isovalue_spin.setValue(0.001)
    assert line in window.summary_label.text()
    assert "were changed since" in window.summary_label.text()


def test_cube_quantity_is_chosen_before_the_file_name(context, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    window = context.menus[MENU]()
    assert window.load_file(os.path.join(SAMPLES, "h2o_631gd.wfn"))
    offered = []
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda _w, title, path, _f: offered.append((title, path)) or ("", ""),
    )
    for action in window.export_cube_button.menu().actions():
        action.trigger()
    assert [os.path.basename(path) for _, path in offered] == [
        "h2o_631gd_esp.cube",
        "h2o_631gd_density.cube",
    ]
    assert "Density" in offered[1][0]


def test_cancel_does_not_wait_for_a_busy_worker(context, monkeypatch):
    import threading
    import time

    from esp_analyzer import gui

    release, entered = threading.Event(), threading.Event()

    def busy(*_args, **_kwargs):
        entered.set()
        release.wait(20)

    monkeypatch.setattr(gui, "build_density_surface", busy)
    monkeypatch.setattr(gui, "_CANCEL_WAIT", 50)
    window = context.menus[MENU]()
    assert window.load_file(os.path.join(SAMPLES, "h2o_631gd.wfn"))
    window.calculate()
    worker = window._worker
    assert entered.wait(10)
    start = time.monotonic()
    try:
        window._cancel_worker()
        assert time.monotonic() - start < 5
        assert worker in gui._ABANDONED
        assert window.calculate_button.isEnabled()
        window.close()
    finally:
        release.set()
    assert worker.wait(10_000)
    QCoreApplication.processEvents()
    assert worker not in gui._ABANDONED
    assert window.result is None


def test_ion_without_electrons_is_named(context, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    path = tmp_path / "nacl.wfn"
    path.write_text(NACL_ECP, encoding="utf-8")
    window = context.menus[MENU]()
    assert window.load_file(str(path))
    assert "No core electrons in the file (ECP): Na1, Cl2" in (
        window.summary_label.text()
    )
    _calculate(window, 0.4, 5.0)
    assert "does not enclose Na1:" in window.summary_label.text()
    out = tmp_path / "out.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a: (str(out), ""))
    window.export_results()
    assert "does not enclose Na1:" in out.read_text(encoding="utf-8")

    assert window.load_file(os.path.join(SAMPLES, "gamess_bih3_sbkjc.wfn"))
    _calculate(window, 0.4, 5.0)
    assert "does not enclose" not in window.summary_label.text()


#: Na+ Cl- as two ECPs leave it: no electron on Na, one s and three p pairs on Cl.
NACL_ECP = """NaCl, constructed
GAUSSIAN            4 MOL ORBITALS      4 PRIMITIVES        2 NUCLEI
  NA    1    (CENTRE  1)   0.00000000  0.00000000  0.00000000  CHARGE =  1.0
  CL    2    (CENTRE  2)   0.00000000  0.00000000  4.46000000  CHARGE =  7.0
CENTRE ASSIGNMENTS    2  2  2  2
TYPE ASSIGNMENTS      1  2  3  4
EXPONENTS  0.4000000D+00 0.3000000D+00 0.3000000D+00 0.3000000D+00
MO    1     MO 0.0        OCC NO =    2.0000000  ORB. ENERGY =   -1.000000
  0.35847000D+00  0.00000000D+00  0.00000000D+00  0.00000000D+00
MO    2     MO 0.0        OCC NO =    2.0000000  ORB. ENERGY =   -0.400000
  0.00000000D+00  0.31655000D+00  0.00000000D+00  0.00000000D+00
MO    3     MO 0.0        OCC NO =    2.0000000  ORB. ENERGY =   -0.400000
  0.00000000D+00  0.00000000D+00  0.31655000D+00  0.00000000D+00
MO    4     MO 0.0        OCC NO =    2.0000000  ORB. ENERGY =   -0.400000
  0.00000000D+00  0.00000000D+00  0.00000000D+00  0.31655000D+00
END DATA
 TOTAL ENERGY =     -14.000000000000 THE VIRIAL(-V/T)=   2.00000000
"""


# -- result files and cube files ---------------------------------------------


def _through_dialogs(monkeypatch, save=None, load=None):
    """Answer the file dialogs of the Results button."""
    from esp_analyzer import results_button

    dialog = results_button.QFileDialog
    several = isinstance(load, list)
    monkeypatch.setattr(dialog, "getSaveFileName", lambda *_a: (save or "", ""))
    monkeypatch.setattr(
        dialog, "getOpenFileName", lambda *_a: ("" if several else load, "")
    )
    monkeypatch.setattr(dialog, "getOpenFileNames", lambda *_a: (load, ""))


def _saved(window, monkeypatch, path):
    """Save the results of *window* with its button."""
    button = window.results_button
    button.update_actions()
    assert button.save_action.isEnabled() and button.load_action.isEnabled()
    # The ending is added; the system has asked before a name that exists comes back.
    name = str(path) if path.exists() else str(path)[: -len(".npz")]
    _through_dialogs(monkeypatch, save=name)
    button.save_action.trigger()
    assert path.is_file()
    return str(path)


def test_results_come_back_without_the_wavefunction_file(
    context, tmp_path, monkeypatch
):
    source, _ = _two_files(tmp_path)
    window = context.menus[MENU]()
    window.results_button.update_actions()
    assert not window.results_button.save_action.isEnabled()
    assert window.load_file(source)
    _calculate(window)
    window.units_combo.setCurrentText("kcal/mol")
    window.opacity_spin.setValue(0.4)
    result = window.result
    text = window.summary_label.text()
    path = _saved(window, monkeypatch, tmp_path / "saved.npz")
    molecule = context.current_molecule
    assert context.get_current_file() == source
    assert window.load_file(path)  # beside the open wavefunction file
    assert context.current_molecule is molecule
    assert context.get_current_file() == source
    window.follow_host()
    assert view.ACTOR_SURFACE in context.plotter.actors
    assert context.menus[MENU]() is window and window.path == path
    window.close()
    os.unlink(source)

    context.project, context.current_molecule = None, None
    window = context.menus[MENU]()
    _through_dialogs(monkeypatch, load=path)
    window.results_button.load_action.trigger()
    assert np.array_equal(window.result["values_au"], result["values_au"])
    assert window.result["stats"] == result["stats"]
    assert window.result["extrema"] == result["extrema"]
    assert window.summary_label.text() == text
    assert window.units_combo.currentText() == "kcal/mol"
    assert window.opacity_spin.value() == 0.4 and window.spacing_spin.value() == 0.45
    assert view.ACTOR_SURFACE in context.plotter.actors
    assert window.export_button.isEnabled() and window._worker is None
    _calculate(window, spacing=0.5)  # the wavefunction is in the file as well
    assert context.save()["wfn"] == path
    window.close()


def test_foreign_result_files_are_refused(context, tmp_path, monkeypatch):
    from esp_analyzer import gui
    from esp_analyzer.results import Results, save_results

    window = context.menus[MENU]()
    assert window.load_file(os.path.join(SAMPLES, "h2o_631gd.wfn"))
    wfn, shown = window.wfn, []
    monkeypatch.setattr(gui.QMessageBox, "warning", lambda *a: shown.append(a[2]))
    for name, plugin_name, match in (
        ("a.npz", "Another Analyzer", "results of the Another"),
        ("b.npz", gui._RESULTS, "incomplete"),
    ):
        path = str(tmp_path / name)
        save_results(path, plugin_name, Results({"wfn": wfn}))
        assert not window.load_file(path)
        assert match in shown.pop()
    assert window.wfn is wfn
    window.close()


OWN_MATERIAL = {"ambient": 0.1, "diffuse": 0.9, "specular": 0.2}
SOFT_MATERIAL = {"ambient": 0.65, "diffuse": 0.25, "specular": 0.0}


class MaterialPlotter(FakePlotter):
    """Gives each actor a real material, and remembers the actors it removed."""

    def __init__(self):
        super().__init__()
        self.removed = []

    @staticmethod
    def actor():
        actor = pv.Actor()
        for key, value in OWN_MATERIAL.items():
            setattr(actor.prop, key, value)
        return actor

    def add_mesh(self, mesh, name, **kwargs):
        assert not set(kwargs) & set(OWN_MATERIAL)
        super().add_mesh(mesh, name, **kwargs)
        self.actors[name] = self.actor()

    def remove_actor(self, name, render=True):
        if name in self.actors:
            self.removed.append(self.actors[name])
        super().remove_actor(name, render=render)


def _material(actor):
    return {key: getattr(actor.prop, key) for key in OWN_MATERIAL}


def _surfaces(context):
    shown = [context.plotter.actors[name] for name in (view.ACTOR_SURFACE,)]
    assert _material(context.plotter.actors["atoms"]) == _material(pv.Actor())
    return shown


def test_soft_shading_changes_only_the_surface_and_survives_a_redraw(context):
    context.plotter = MaterialPlotter()
    window = _calculated_water(context)
    assert window.soft_check.text() == "Soft shading"
    assert not window.soft_check.isChecked()
    first = _surfaces(context)
    assert all(_material(actor) == OWN_MATERIAL for actor in first)

    for _ in range(2):  # applied to the surface that is shown, without drawing it anew
        window.soft_check.setChecked(True)
        assert all(a is b for a, b in zip(_surfaces(context), first))
        assert all(_material(actor) == SOFT_MATERIAL for actor in first)
        window.soft_check.setChecked(False)
        assert all(a is b for a, b in zip(_surfaces(context), first))
        assert all(_material(actor) == OWN_MATERIAL for actor in first)

    window.soft_check.setChecked(True)
    window.opacity_spin.setValue(0.5)
    window.draw() if hasattr(window, "draw") else window._redraw()
    again = _surfaces(context)
    assert all(a is not b for a, b in zip(again, first))
    assert all(_material(actor) == SOFT_MATERIAL for actor in again)
    window.soft_check.setChecked(
        False
    )  # also right for a surface drawn while it was on
    assert all(_material(actor) == OWN_MATERIAL for actor in _surfaces(context))
    window.close()


def test_soft_shading_values_can_be_changed(context):
    context.plotter = MaterialPlotter()
    window = _calculated_water(context)
    check = window.soft_check
    values = {key: spin.value() for key, spin in check.spins.items()}
    assert values == SOFT_MATERIAL
    assert not any(spin.isEnabled() for spin in check.spins.values())
    first = _surfaces(context)
    check.setChecked(True)
    assert all(spin.isEnabled() for spin in check.spins.values())
    chosen = {"ambient": 0.4, "diffuse": 0.5, "specular": 0.3}
    for key, value in chosen.items():
        check.spins[key].setValue(value)
    assert all(a is b for a, b in zip(_surfaces(context), first))
    assert all(_material(actor) == chosen for actor in first)
    window.opacity_spin.setValue(0.5)
    assert all(_material(actor) == chosen for actor in _surfaces(context))
    check.setChecked(False)
    assert not any(spin.isEnabled() for spin in check.spins.values())
    assert all(_material(actor) == OWN_MATERIAL for actor in _surfaces(context))
    check.setChecked(True)  # the values stay until the window is closed
    assert all(_material(actor) == chosen for actor in _surfaces(context))
    window.close()
    assert {key: spin.value() for key, spin in check.spins.items()} == SOFT_MATERIAL
    window = _calculated_water(context)
    values = {key: spin.value() for key, spin in window.soft_check.spins.items()}
    assert values == SOFT_MATERIAL
    window.close()


@pytest.mark.parametrize("leave", ["close", "reject", "new document"])
def test_soft_shading_ends_with_the_window(context, leave):
    context.plotter = MaterialPlotter()
    window = _calculated_water(context)
    window.soft_check.setChecked(True)
    shown = _surfaces(context)
    context.plotter.removed.clear()
    if leave == "new document":
        for reset in context.resets:
            reset()
    else:
        getattr(window, leave)()
    assert not window.isVisible() and not window.soft_check.isChecked()
    assert set(shown) <= set(context.plotter.removed)
    assert all(_material(actor) == OWN_MATERIAL for actor in shown)
    assert list(context.plotter.actors) == ["atoms"]
    assert _material(context.plotter.actors["atoms"]) == _material(pv.Actor())

    window = _calculated_water(context)
    assert not window.soft_check.isChecked()
    assert all(_material(actor) == OWN_MATERIAL for actor in _surfaces(context))
    window.close()


def test_soft_shading_is_not_stored(context, tmp_path, monkeypatch):
    context.plotter = MaterialPlotter()
    window = _calculated_water(context)
    project, modified = context.save(), context.modified
    plain = _saved(window, monkeypatch, tmp_path / "plain.npz")
    window.soft_check.setChecked(True)
    assert context.save() == project and context.modified == modified
    path = _saved(window, monkeypatch, tmp_path / "soft.npz")
    with np.load(plain) as one, np.load(path) as other:
        assert set(one.files) == set(other.files)
        assert all(np.array_equal(one[key], other[key]) for key in one.files)

    assert window.load_file(path)  # the option stays as it is
    assert window.soft_check.isChecked()
    assert all(_material(actor) == SOFT_MATERIAL for actor in _surfaces(context))
    window.close()
    assert not list(tmp_path.glob("settings.json")) or "soft" not in (
        tmp_path / "settings.json"
    ).read_text(encoding="utf-8")


def test_color_bar_can_be_switched_off(context, tmp_path, monkeypatch):
    plotter = context.plotter = MaterialPlotter()
    shown = []
    add_mesh = plotter.add_mesh

    def recorded(mesh, name, show_scalar_bar=None, **kwargs):
        shown.append(show_scalar_bar)
        add_mesh(mesh, name, show_scalar_bar=show_scalar_bar, **kwargs)

    plotter.add_mesh = recorded
    window = _calculated_water(context)
    assert window.bar_check.isChecked() and set(shown) == {True}
    window.soft_check.setChecked(True)
    project = context.save()
    shown.clear()
    window.bar_check.setChecked(False)
    assert shown == [False]
    window.opacity_spin.setValue(0.5)
    assert shown == [False, False]
    window.opacity_spin.setValue(0.85)
    assert all(_material(actor) == SOFT_MATERIAL for actor in _surfaces(context))
    assert context.save() == project
    path = _saved(window, monkeypatch, tmp_path / "saved.npz")
    shown.clear()
    assert window.load_file(path)
    assert not window.bar_check.isChecked() and set(shown) == {False}
    shown.clear()
    window.bar_check.setChecked(True)
    assert shown == [True]
    window.bar_check.setChecked(False)
    window.close()

    shown.clear()
    window = _calculated_water(context)
    assert window.bar_check.isChecked() and set(shown) == {True}
    window.close()


def test_color_bar_is_at_the_bottom_right_and_goes_with_the_surface(context):
    """PyVista removes a bar by itself only if it chose the place."""
    plotter = context.plotter = MaterialPlotter()
    bars = {}
    add_mesh = plotter.add_mesh

    def recorded(mesh, name, show_scalar_bar=None, scalar_bar_args=None, **kwargs):
        if show_scalar_bar and scalar_bar_args:
            bars[scalar_bar_args["title"]] = scalar_bar_args
        add_mesh(mesh, name, **kwargs)

    def remove_scalar_bar(title, render=True):
        del bars[title]

    plotter.add_mesh, plotter.remove_scalar_bar = recorded, remove_scalar_bar
    window = _calculated_water(context)
    (bar,) = bars.values()
    assert bar["position_x"] + bar["width"] == pytest.approx(0.95)
    assert bar["position_y"] < 0.1 and not bar["vertical"]
    window.bar_check.setChecked(False)
    assert not bars
    window.bar_check.setChecked(True)
    assert len(bars) == 1
    window.close()
    assert not bars
