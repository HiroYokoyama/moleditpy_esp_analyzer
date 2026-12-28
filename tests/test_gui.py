"""GUI, worker, 3D rendering, CSV export, and project-lifecycle tests."""

from __future__ import annotations

import os
from unittest.mock import MagicMock

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("rdkit")
pv = pytest.importorskip("pyvista")

from PySide6.QtCore import QCoreApplication

import esp_analyzer as plugin
from esp_analyzer import view
from esp_analyzer.gui import EspDialog, export_csv, shortened
from esp_analyzer.surface import HARTREE_TO_KCAL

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
