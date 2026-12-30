"""GUI, worker, 3D rendering, CSV export, and project-lifecycle tests."""

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("rdkit")
pv = pytest.importorskip("pyvista")

from PySide6.QtCore import QCoreApplication, QEvent, Qt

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


def test_results_dropped_when_another_molecule_is_shown(context):
    window = _calculated_water(context)
    context.current_molecule = _benzene()
    context.draw_molecule_3d(context.current_molecule)
    window.opacity_spin.setValue(0.5)
    assert view.ACTOR_SURFACE not in context.plotter.actors
    assert context.save() == {}
    window.follow_host()
    assert window.result is None
    assert window.wfn is None
    assert window.table.rowCount() == 0
    assert not window.calculate_button.isEnabled()
    assert not window.export_button.isEnabled()
    assert not window.export_cube_button.isEnabled()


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
    first.show_extrema_check.setChecked(False)
    state = json.loads(json.dumps(first.state_for_project()))
    first.close()

    second = EspDialog(context)
    second.show()
    assert second.restore(path, state)
    assert second.range_combo.currentText() == "Manual"
    assert (second.min_spin.value(), second.max_spin.value()) == (-20.0, 30.0)
    assert second.min_spin.isEnabled() and second.max_spin.isEnabled()
    assert second.show_surface_check.isChecked()
    assert not second.show_extrema_check.isChecked()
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
        assert third.show_extrema_check.isChecked()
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
