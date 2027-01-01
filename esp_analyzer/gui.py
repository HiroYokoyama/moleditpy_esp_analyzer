"""The ESP Analyzer window, background worker, and 3D overlay controller."""

from __future__ import annotations

import csv
import logging
import math
import os
import threading

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from . import PLUGIN_NAME, PLUGIN_VERSION, _current_wfn_file, _same_path, view
from .cube import export_gaussian_cube
from .esp import (
    ElectrostaticPotential,
    missing_electrons_note,
    validate_wavefunction,
)
from .results import (
    is_result_file,
    load_results,
    save_results,
)
from .results_button import ResultsButton
from .soft_shading import SoftShadingCheck
from .surface import (
    HARTREE_TO_KCAL,
    build_density_surface,
    compute_surface_statistics,
    find_surface_extrema,
    from_results,
    to_results,
)
from .wavefunction import BOHR_TO_ANGSTROM, WfnError, read_wfn

_LOG = logging.getLogger(__name__)
_RESULTS = "ESP Analyzer"
_SAME_ATOM = 0.01  # Angstrom
_CANCEL_WAIT = 2000  # ms that Cancel waits for the worker
_ABANDONED = set()  # cancelled workers that are still running


def _abandon(worker):
    """Let a cancelled worker end on its own; it must not be destroyed while running."""
    worker.setParent(None)
    _ABANDONED.add(worker)

    def release():
        if worker in _ABANDONED:
            _ABANDONED.discard(worker)
            worker.deleteLater()

    worker.finished.connect(release)
    if worker.isFinished():  # it ended before the connection was made
        release()


def atom_names(wfn, indices, limit=4):
    """Short list such as "Na1, Cl2 (+3 more)"."""
    names = [f"{wfn.symbols[i] or '?'}{i + 1}" for i in indices]
    more = f" (+{len(names) - limit} more)" if len(names) > limit else ""
    return ", ".join(names[:limit]) + more


def dropped_file(event):
    """The first wavefunction file of a drag, or None."""
    for url in event.mimeData().urls():
        path = url.toLocalFile()
        if path.lower().endswith((".wfn", ".wfx")) and os.path.isfile(path):
            return path
    return None


def discard(window):
    """Delete a closed window, unless a modal dialog is still active."""
    if QApplication.activeModalWidget() is None:
        window.deleteLater()


def file_stamp(path):
    """Modification time and size of *path*, or None if it cannot be read."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def shortened(name, length=50):
    """Shorten a long file name from the middle so it does not widen the window."""
    if len(name) <= length:
        return name
    return f"{name[: length // 2]}…{name[-(length // 2 - 1) :]}"


def build_molecule(wfn):
    """Build an RDKit molecule with the geometry of *wfn*, connected by distance."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds
    from rdkit.Geometry import Point3D

    mol = Chem.RWMol()
    conformer = Chem.Conformer(len(wfn.symbols))
    table = Chem.GetPeriodicTable()
    for index, (symbol, xyz) in enumerate(
        zip(wfn.symbols, wfn.coords * BOHR_TO_ANGSTROM)
    ):
        charge = float(wfn.charges[index]) if index < len(wfn.charges) else 0.0
        if not math.isfinite(charge) or charge <= 0.0:
            number = 0
        elif symbol in ("D", "T"):
            number = 1
        else:
            try:
                number = table.GetAtomicNumber(symbol)
            except RuntimeError:
                rounded = round(charge)
                number = rounded if 1 <= rounded <= 118 else 0
        atom = Chem.Atom(number)
        if number == 1:
            if symbol == "D":
                atom.SetIsotope(2)
            elif symbol == "T":
                atom.SetIsotope(3)
        atom.SetNoImplicit(True)
        mol.AddAtom(atom)
        conformer.SetAtomPosition(index, Point3D(*map(float, xyz)))
    mol.AddConformer(conformer)
    if all(atom.GetAtomicNum() for atom in mol.GetAtoms()):
        rdDetermineBonds.DetermineConnectivity(mol)
    else:
        real_indices = [
            i for i, atom in enumerate(mol.GetAtoms()) if atom.GetAtomicNum() > 0
        ]
        if len(real_indices) >= 2:
            sub = Chem.RWMol()
            sub_conf = Chem.Conformer(len(real_indices))
            for new_idx, old_idx in enumerate(real_indices):
                sub.AddAtom(Chem.Atom(mol.GetAtomWithIdx(old_idx).GetAtomicNum()))
                sub_conf.SetAtomPosition(new_idx, conformer.GetAtomPosition(old_idx))
            sub.AddConformer(sub_conf)
            rdDetermineBonds.DetermineConnectivity(sub)
            for bond in sub.GetBonds():
                mol.AddBond(
                    real_indices[bond.GetBeginAtomIdx()],
                    real_indices[bond.GetEndAtomIdx()],
                    bond.GetBondType(),
                )
    result = mol.GetMol()
    result.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(result)
    return result


def share_molecule(context, mol):
    """Make *mol*, whose bonds come from the distances alone, the host's molecule.

    MoleditPy then offers no 3D optimization and takes the properties from the atoms,
    as for an XYZ file read without bond orders.
    """
    mol.SetIntProp("_xyz_skip_checks", 1)
    host = context.get_main_window()
    if host is not None:
        host.is_xyz_derived = True
    context.current_molecule = mol


def same_geometry(first, second):
    """Whether two RDKit molecules have the same elements at the same positions."""
    if first is None or second is None:
        return False
    if first.GetNumAtoms() != second.GetNumAtoms():
        return False
    if first.GetNumConformers() == 0 or second.GetNumConformers() == 0:
        return False
    if [a.GetAtomicNum() for a in first.GetAtoms()] != [
        a.GetAtomicNum() for a in second.GetAtoms()
    ]:
        return False
    return bool(
        np.allclose(
            first.GetConformer().GetPositions(),
            second.GetConformer().GetPositions(),
            rtol=0.0,
            atol=_SAME_ATOM,
        )
    )


class EspWorker(QThread):
    """Computes density isosurface, exact ESP, statistics, and extrema off-thread."""

    progress = Signal(str, int)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, wfn, isovalue, spacing, padding, parent=None):
        super().__init__(parent)
        self._wfn = wfn
        self._isovalue = float(isovalue)
        self._spacing = float(spacing)
        self._padding = float(padding)
        self._stop_event = threading.Event()

    def requestInterruption(self):
        self._stop_event.set()
        super().requestInterruption()

    def _stopped(self):
        return self._stop_event.is_set()

    def _advance(self, stage, fraction):
        """Report the progress; False once the user has cancelled."""
        self.progress.emit(stage, int(100 * fraction))  # returns True in PySide6
        return not self._stopped()

    def run(self):
        try:
            self.progress.emit("Building electron-density isosurface...", 0)
            surface = build_density_surface(
                self._wfn,
                isovalue=self._isovalue,
                spacing=self._spacing,
                padding=self._padding,
                progress=lambda frac: self._advance(
                    "Building electron-density isosurface...", frac
                ),
                stop=self._stopped,
            )
            if self._stopped():
                return
            if surface is None or surface.n_points == 0:
                self.failed.emit(
                    f"No electron-density isosurface was found at rho = {self._isovalue:g} a.u."
                )
                return

            self.progress.emit("Expanding wavefunction density...", 0)
            potential = ElectrostaticPotential(self._wfn, stop=self._stopped)
            if self._stopped():
                return

            points_bohr = np.asarray(surface.points, dtype=float) / BOHR_TO_ANGSTROM
            workers = max(1, min(4, (os.cpu_count() or 2) - 1))
            values_au = potential.evaluate(
                points_bohr,
                progress=lambda frac: self._advance(
                    "Evaluating electrostatic potential...", frac
                ),
                workers=workers,
            )
            if values_au is None or self._stopped():
                return

            stats = compute_surface_statistics(surface, values_au)
            extrema = find_surface_extrema(surface, values_au, wfn=self._wfn)
        except InterruptedError:
            return
        except Exception as exc:  # noqa: BLE001 - worker thread must report errors
            _LOG.exception("ESP Analyzer: calculation failed")
            self.failed.emit(str(exc))
            return

        self.succeeded.emit(
            {
                "surface": surface,
                "values_au": values_au,
                "stats": stats,
                "extrema": extrema,
                "isovalue": self._isovalue,
                "spacing": self._spacing,
                "padding": self._padding,
                "version": PLUGIN_VERSION,
                "bare_atoms": [
                    int(i) for i in surface.field_data.get("bare_atoms", ())
                ],
            }
        )


class CubeExportWorker(QThread):
    """Evaluates an ESP or electron-density 3D grid and writes a Gaussian .cube file."""

    progress = Signal(str, int)
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(self, path, wfn, spacing, padding, kind, source_name="", parent=None):
        super().__init__(parent)
        self._path = path
        self._wfn = wfn
        self._spacing = float(spacing)
        self._padding = float(padding)
        self._kind = kind
        self._source_name = source_name
        self._stop_event = threading.Event()

    def requestInterruption(self):
        self._stop_event.set()
        super().requestInterruption()

    def _stopped(self):
        return self._stop_event.is_set()

    def _advance(self, stage, fraction):
        """Report the progress; False once the user has cancelled."""
        self.progress.emit(stage, int(100 * fraction))  # returns True in PySide6
        return not self._stopped()

    def run(self):
        label = (
            "Exporting ESP cube..."
            if self._kind == "esp"
            else "Exporting electron-density cube..."
        )
        try:
            self.progress.emit(label, 0)
            workers = max(1, min(4, (os.cpu_count() or 2) - 1))
            ok = export_gaussian_cube(
                self._path,
                self._wfn,
                spacing=self._spacing,
                padding=self._padding,
                kind=self._kind,
                source_name=self._source_name,
                progress=lambda frac: self._advance(label, frac),
                stop=self._stopped,
                workers=workers,
            )
            if not ok or self._stopped():
                return
        except InterruptedError:
            return
        except Exception as exc:  # noqa: BLE001 - worker thread must report errors
            _LOG.exception("ESP Analyzer: cube export failed")
            self.failed.emit(str(exc))
            return

        self.succeeded.emit(self._path)


def export_csv(path, stats, extrema, source_name="", parameters=(), notes=()):
    """Write surface statistics and extrema to *path* as CSV.

    *parameters* are rows (name, value, unit) that say how they were calculated.
    """
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["# ESP Analyzer Summary"])
        if source_name:
            writer.writerow(["File", source_name])
        for note in notes:
            writer.writerow(["Note", note])
        writer.writerow(["Metric", "Value", "Units"])
        writer.writerows(parameters)
        writer.writerow(["Surface Area", f"{stats['area_ang2']:.4f}", "Angstrom^2"])
        writer.writerow(
            ["Positive Area", f"{stats['pos_area_ang2']:.4f}", "Angstrom^2"]
        )
        writer.writerow(
            ["Negative Area", f"{stats['neg_area_ang2']:.4f}", "Angstrom^2"]
        )
        writer.writerow(["V_min", f"{stats['v_min_au']:.6f}", "a.u."])
        writer.writerow(["V_max", f"{stats['v_max_au']:.6f}", "a.u."])
        writer.writerow(["V_min", f"{stats['v_min_kcal']:.3f}", "kcal/mol"])
        writer.writerow(["V_max", f"{stats['v_max_kcal']:.3f}", "kcal/mol"])
        writer.writerow(["V_mean", f"{stats['v_mean_au']:.6f}", "a.u."])
        writer.writerow(["V_pos_mean", f"{stats['v_pos_mean_au']:.6f}", "a.u."])
        writer.writerow(["V_neg_mean", f"{stats['v_neg_mean_au']:.6f}", "a.u."])
        writer.writerow(["sigma_tot^2", f"{stats['sigma_tot_sq_au2']:.6e}", "a.u.^2"])
        writer.writerow(["nu (balance)", f"{stats['nu']:.4f}", ""])
        writer.writerow(["Pi", f"{stats['pi_au']:.6f}", "a.u."])
        writer.writerow([])
        writer.writerow(["# Surface Extrema"])
        writer.writerow(
            [
                "Type",
                "V (a.u.)",
                "V (kcal/mol)",
                "X (Angstrom)",
                "Y (Angstrom)",
                "Z (Angstrom)",
                "Nearest Atom",
            ]
        )
        for item in extrema:
            writer.writerow(
                [
                    item["kind"],
                    f"{item['value_au']:.6f}",
                    f"{item['value_kcal']:.3f}",
                    f"{item['x_ang']:.4f}",
                    f"{item['y_ang']:.4f}",
                    f"{item['z_ang']:.4f}",
                    item["nearest_atom"],
                ]
            )


class EspDialog(QDialog):
    """Loads a .wfn/.wfx file, computes ESP on an isosurface, and renders it."""

    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.context = context
        self.wfn = None
        self.path = ""
        self.result = None
        self.opening = False
        self._molecule = None
        self._stamp = None
        self._worker = None
        self._progress = None
        self._updating_range = False
        self._in_file_dialog = False
        self._closing = False
        self._host_file = None  # file of MoleditPy when this one was loaded
        self._hidden = ""  # why the result is not drawn, or ""
        #: Wavefunction file opened in MoleditPy after the one of this window, or ""
        self.newer_file = ""
        self.results_for = None  # the file that the host had open with these results
        self._load_text = ""
        self._last_scale = 1.0
        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.follow_host)

        self.setWindowTitle(f"{PLUGIN_NAME} (v{PLUGIN_VERSION})")
        self.setAcceptDrops(True)
        self.resize(780, 520)

        layout = QVBoxLayout(self)

        # Top file bar
        top = QHBoxLayout()
        self.open_button = QPushButton("Open WFN/WFX File...")
        self.open_button.setToolTip(
            "Or drag and drop a .wfn/.wfx file onto this window"
        )
        self.open_button.clicked.connect(self.choose_file)
        self.calculate_button = QPushButton("Calculate ESP")
        self.calculate_button.setEnabled(False)
        self.calculate_button.clicked.connect(self.calculate)
        self.export_button = QPushButton("Export CSV...")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_results)
        self.export_cube_button = QPushButton("Export Cube...")
        self.export_cube_button.setEnabled(False)
        cube_menu = QMenu(self.export_cube_button)
        cube_menu.addAction(
            "Electrostatic potential...", lambda: self.export_cube("esp")
        )
        cube_menu.addAction("Electron density...", lambda: self.export_cube("density"))
        self.export_cube_button.setMenu(cube_menu)
        self.file_label = QLabel("No wavefunction file loaded.")
        top.addWidget(self.open_button)
        top.addWidget(self.calculate_button)
        top.addWidget(self.export_button)
        top.addWidget(self.export_cube_button)
        self.results_button = ResultsButton(
            self, PLUGIN_NAME, "esp", self.load_file, self.context.show_status_message
        )
        top.addWidget(self.results_button)
        top.addWidget(self.file_label, 1)
        layout.addLayout(top)

        # Calculation parameters
        calc_group = QGroupBox("Isosurface Parameters")
        calc_row = QHBoxLayout(calc_group)
        calc_row.addWidget(QLabel("Isovalue (a.u.):"))
        self.isovalue_spin = QDoubleSpinBox()
        self.isovalue_spin.setDecimals(4)
        self.isovalue_spin.setRange(0.0001, 0.1)
        self.isovalue_spin.setSingleStep(0.0005)
        self.isovalue_spin.setValue(0.0010)
        calc_row.addWidget(self.isovalue_spin)

        calc_row.addWidget(QLabel("Grid spacing (Bohr):"))
        self.spacing_spin = QDoubleSpinBox()
        self.spacing_spin.setDecimals(2)
        self.spacing_spin.setRange(0.08, 1.00)
        self.spacing_spin.setSingleStep(0.05)
        self.spacing_spin.setValue(0.25)
        calc_row.addWidget(self.spacing_spin)

        calc_row.addWidget(QLabel("Padding (Bohr):"))
        self.padding_spin = QDoubleSpinBox()
        self.padding_spin.setDecimals(1)
        self.padding_spin.setRange(2.0, 12.0)
        self.padding_spin.setSingleStep(1.0)
        self.padding_spin.setValue(6.0)
        calc_row.addWidget(self.padding_spin)
        calc_row.addStretch(1)
        layout.addWidget(calc_group)
        for spin in (self.isovalue_spin, self.spacing_spin, self.padding_spin):
            spin.valueChanged.connect(self._mark_stale)

        # Display controls
        vis_group = QGroupBox("3D Display")
        vis_layout = QVBoxLayout(vis_group)
        vis_row1 = QHBoxLayout()
        self.show_surface_check = QCheckBox("Show ESP surface")
        self.show_surface_check.setChecked(True)
        self.show_surface_check.toggled.connect(self._redraw)
        self.show_extrema_check = QCheckBox("Show extrema markers")
        self.show_extrema_check.setChecked(False)
        self.show_extrema_check.toggled.connect(self._redraw)

        vis_row1.addWidget(self.show_surface_check)
        vis_row1.addWidget(self.show_extrema_check)
        vis_row1.addWidget(QLabel("Units:"))
        self.units_combo = QComboBox()
        self.units_combo.addItems(["a.u.", "kcal/mol"])
        self.units_combo.currentIndexChanged.connect(self._on_units_changed)
        vis_row1.addWidget(self.units_combo)

        vis_row1.addWidget(QLabel("Colormap:"))
        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(view.COLORMAPS)
        self.cmap_combo.currentIndexChanged.connect(self._redraw)
        vis_row1.addWidget(self.cmap_combo)

        self.bar_check = QCheckBox("Show color bar")
        self.bar_check.setChecked(True)
        self.bar_check.setToolTip(
            "Not saved: on again when the window is opened again."
        )
        self.bar_check.toggled.connect(self._redraw)
        vis_row1.addWidget(self.bar_check)
        vis_row1.addStretch(1)
        vis_layout.addLayout(vis_row1)

        vis_row2 = QHBoxLayout()
        vis_row2.addWidget(QLabel("Range:"))
        self.range_combo = QComboBox()
        self.range_combo.addItems(["Symmetric", "Min-Max", "Manual"])
        self.range_combo.currentIndexChanged.connect(self._on_range_mode_changed)
        vis_row2.addWidget(self.range_combo)

        vis_row2.addWidget(QLabel("Min:"))
        self.min_spin = QDoubleSpinBox()
        self.min_spin.setDecimals(4)
        self.min_spin.setRange(-10000.0, 10000.0)
        self.min_spin.setSingleStep(0.01)
        self.min_spin.setEnabled(False)
        self.min_spin.valueChanged.connect(self._redraw)
        vis_row2.addWidget(self.min_spin)

        vis_row2.addWidget(QLabel("Max:"))
        self.max_spin = QDoubleSpinBox()
        self.max_spin.setDecimals(4)
        self.max_spin.setRange(-10000.0, 10000.0)
        self.max_spin.setSingleStep(0.01)
        self.max_spin.setEnabled(False)
        self.max_spin.valueChanged.connect(self._redraw)
        vis_row2.addWidget(self.max_spin)

        vis_row2.addWidget(QLabel("Opacity:"))
        self.opacity_spin = QDoubleSpinBox()
        self.opacity_spin.setDecimals(2)
        self.opacity_spin.setRange(0.05, 1.00)
        self.opacity_spin.setSingleStep(0.05)
        self.opacity_spin.setValue(0.85)
        self.opacity_spin.valueChanged.connect(self._redraw)
        vis_row2.addWidget(self.opacity_spin)
        vis_row2.addStretch(1)
        vis_layout.addLayout(vis_row2)

        self.soft_check = SoftShadingCheck(self.context, (view.ACTOR_SURFACE,))
        vis_layout.addLayout(self.soft_check.row)
        layout.addWidget(vis_group)

        # Summary stats
        self.summary_label = QLabel("Surface statistics will appear after calculation.")
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        # Extrema table
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            [
                "Type",
                "V (a.u.)",
                "V (kcal/mol)",
                "X (Å)",
                "Y (Å)",
                "Z (Å)",
                "Nearest Atom",
            ]
        )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        layout.addWidget(self.table, 1)

        # Everything that a project stores
        for signal in (
            *(
                spin.valueChanged
                for spin in (
                    self.isovalue_spin,
                    self.spacing_spin,
                    self.padding_spin,
                    self.min_spin,
                    self.max_spin,
                    self.opacity_spin,
                )
            ),
            *(
                combo.currentIndexChanged
                for combo in (self.units_combo, self.cmap_combo, self.range_combo)
            ),
            self.show_surface_check.toggled,
            self.show_extrema_check.toggled,
        ):
            signal.connect(self._on_option_changed)

    def _on_option_changed(self):
        """Mark the project as modified if the user changed something it stores."""
        if not self._updating_range and self.path and not self._hidden:
            self.context.mark_project_modified()

    def dragEnterEvent(self, event):
        if dropped_file(event):
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = dropped_file(event)
        if path:
            self.load_file(path)

    def choose_file(self):
        if self._in_file_dialog:
            return
        self._in_file_dialog = True
        try:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Open Wavefunction File",
                os.path.dirname(self.path) if self.path else "",
                "Wavefunction files (*.wfn *.wfx);;All files (*)",
            )
        finally:
            self._in_file_dialog = False
        if path and self.isVisible():
            self.load_file(path)

    def is_busy(self):
        return self._worker is not None

    def results_writer(self):
        """A function that saves the present result to a path, or None."""
        wfn, result = self.wfn, self.result
        if wfn is None or result is None:
            return None
        used = {key: result[key] for key in ("isovalue", "spacing", "padding")}
        data = {"settings": {**self._options(), **used}}

        def write(path):
            save_results(path, _RESULTS, to_results(wfn, result, data))
            if self.wfn is wfn and _same_path(path, self.path):
                self._stamp = file_stamp(path)

        return write

    def load_file(self, path, load_molecule=True):
        """Read a .wfn/.wfx or result file and display its molecule in MoleditPy.

        Without *load_molecule* the file must belong to the molecule already shown.
        """
        stamp = file_stamp(path)  # before reading, to notice a write meanwhile
        saved = result = None
        try:
            if is_result_file(path):
                saved = load_results(path, _RESULTS)
            wfn = read_wfn(path) if saved is None else saved.wfn
            validate_wavefunction(wfn)
            if saved is not None:
                result = from_results(saved)
        except IndexError:
            # Out-of-range primitive type numbers fail inside the shared
            # reader while building powers; present it cleanly here.
            QMessageBox.warning(
                self,
                PLUGIN_NAME,
                "The file has functions beyond g, which are not supported.",
            )
            return False
        except (OSError, WfnError, MemoryError) as exc:
            QMessageBox.warning(self, PLUGIN_NAME, str(exc))
            return False

        molecule = build_molecule(wfn)
        shown = same_geometry(molecule, self.context.current_molecule)
        if not shown:
            if not load_molecule:
                self.context.show_status_message(
                    f"ESP Analyzer: {os.path.basename(path)} does not match the "
                    "molecule of the project."
                )
                return False
            if not self._prepare_host_for_new_file():
                return False
        self._cancel_worker()
        view.clear_all(self.context.plotter)
        self.wfn = wfn
        self._molecule = molecule
        self._stamp = stamp
        self.path = path
        self.result = None
        self._hidden = ""
        self.newer_file = ""
        self._sync_export_buttons()
        self.table.setRowCount(0)
        cores = wfn.missing_cores()
        ecp_note = (
            f"\nNo core electrons in the file (ECP): {atom_names(wfn, cores)}. The "
            "potential uses their effective nuclear charges."
            if cores
            else ""
        )
        self._load_text = (
            f"Loaded {len(wfn.symbols)} atoms, {len(wfn.occupations)} orbitals, "
            f"{len(wfn.exponents)} primitives ({wfn.all_electrons:.2f} e). "
            "Click Calculate ESP to compute the isosurface."
            f"{self._electron_note()}{ecp_note}"
        )
        self._update_summary()
        self.file_label.setText(shortened(os.path.basename(path)))

        if load_molecule:
            self._show_molecule(shown)
            self._name_document(new=not shown)
        self._host_file = self.context.get_current_file()
        # The host may still show the wavefunction file; the results belong to it.
        self.results_for = None if saved is None else self._host_file
        self.timer.start()
        if saved is not None:
            self._take_options(saved.options())
            self._apply_result(result)
        return True

    def _prepare_host_for_new_file(self):
        """Offer to save the open document, then clear it; False if the user cancels."""
        host = self.context.get_main_window()
        if host is None:
            return True
        if not host.state_manager.check_unsaved_changes():
            return False
        self._cancel_worker()
        self.opening = True
        try:
            host.edit_actions_manager.clear_all(skip_check=True)
        finally:
            self.opening = False
        return True

    def _show_molecule(self, shown):
        from rdkit import Chem

        self.opening = True
        try:
            if shown:  # keep the molecule of the document, with its bond orders
                mol = self.context.current_molecule
            else:
                mol = Chem.Mol(self._molecule)
                share_molecule(self.context, mol)
            self.context.draw_molecule_3d(mol)
            self.context.enter_3d_viewer_mode()
            self.context.reset_3d_camera()
        finally:
            self.opening = False

    def _name_document(self, new):
        """Give the document the name of the file and its molecule as first undo state.

        A project or a structure file keeps its name, and no undo step is lost.
        """
        current = self.context.get_current_file()
        if not is_result_file(self.path) and (
            new or not current or _current_wfn_file(self.context)
        ):
            self.context.set_current_file(self.path)
        host = self.context.get_main_window()
        if host is None:
            return
        edits = host.edit_actions_manager
        if new:
            edits.reset_history()
            host.set_has_unsaved_changes(False)
        elif (
            _same_path(current, self.path)
            and len(edits.undo_stack) <= 1
            and not edits.redo_stack
        ):
            unsaved = host.state_manager.has_unsaved_changes
            edits.reset_history()
            host.set_has_unsaved_changes(unsaved)
        host.state_manager.update_window_title()

    def is_shown(self):
        """Whether MoleditPy still shows the molecule of the loaded file."""
        return self.wfn is not None and same_geometry(
            self._molecule, self.context.current_molecule
        )

    def follow_host(self):
        """Hide the result while it does not belong to what MoleditPy shows."""
        if self.wfn is None:
            self.timer.stop()
            return
        current = _current_wfn_file(self.context)
        if current and _same_path(current, self.path):
            self.newer_file = ""
        elif current and not _same_path(current, self._host_file):
            self.newer_file = current
        name = os.path.basename(self.path)
        if self.newer_file:
            newer = os.path.basename(self.newer_file)
            hidden = (
                f"Hidden: this result belongs to {name}, but {newer} is open. Choose "
                f"ESP Analyzer in the menu again to load {newer}."
            )
        elif not self.is_shown():
            hidden = (
                f"Hidden: the molecule shown differs from the geometry of {name}. "
                "Undo the change to see the result again."
            )
        else:
            hidden = ""
        if hidden != self._hidden:
            self._hidden = hidden
            view.clear_all(self.context.plotter)
            self._update_summary()
            self._sync_export_buttons()
            if hidden:
                self.context.show_status_message(f"ESP Analyzer: {hidden}")
            self._redraw()
        elif self._overlay_is_missing():
            self._redraw()

    def _forget_file(self, reason):
        """Drop the wavefunction and everything calculated from it."""
        self.timer.stop()
        self._cancel_worker()
        view.clear_all(self.context.plotter)
        self.wfn = None
        self.path = ""
        self.result = None
        self._molecule = None
        self._stamp = None
        self._hidden = ""
        self.newer_file = ""
        self._sync_export_buttons()
        self.table.setRowCount(0)
        self.file_label.setText("No wavefunction file loaded.")
        self.summary_label.setText(reason)

    def _reload_if_rewritten(self):
        """Read the file again if it changed on disk; False if that failed."""
        stamp = file_stamp(self.path)
        if stamp is None or stamp == self._stamp:
            return True
        name = os.path.basename(self.path)
        if not self.load_file(self.path):
            self._forget_file(f"{name} changed on disk and was not read again.")
            return False
        self.context.show_status_message(
            f"ESP Analyzer: {name} changed on disk and was read again."
        )
        return True

    def _overlay_is_missing(self):
        """Whether MoleditPy removed actors that should be shown, by redrawing."""
        if self.result is None or self._hidden or self.context.plotter is None:
            return False
        wanted = []
        if self.show_surface_check.isChecked():
            wanted.append(view.ACTOR_SURFACE)
        if self.show_extrema_check.isChecked():
            kinds = {item["kind"] for item in self.result["extrema"]}
            wanted += [view.ACTOR_MAXIMA] if "Max" in kinds else []
            wanted += [view.ACTOR_MINIMA] if "Min" in kinds else []
        return any(name not in self.context.plotter.actors for name in wanted)

    def _result_is_stale(self):
        """Whether the shown result was computed with other parameters."""
        if self.result is None:
            return False
        current = (
            self.isovalue_spin.value(),
            self.spacing_spin.value(),
            self.padding_spin.value(),
        )
        used = (
            self.result.get("isovalue"),
            self.result.get("spacing"),
            self.result.get("padding"),
        )
        return current != used

    def _sync_export_buttons(self):
        """CSV needs a current result; the others need the molecule of the file.

        A stale surface result therefore blocks only the CSV export. Cube
        export uses the current spacing/padding (the isovalue is irrelevant
        to it), so it stays available whenever no worker is busy.
        """
        busy = self._worker is not None
        stale = self._result_is_stale()
        self.export_button.setEnabled(
            self.result is not None and not stale and not busy
        )
        ready = self.wfn is not None and not self._hidden and not busy
        self.calculate_button.setEnabled(ready)
        self.export_cube_button.setEnabled(ready)

    def _mark_stale(self):
        """Block CSV export and warn when parameters no longer match."""
        self._sync_export_buttons()
        self._update_summary()
        if self._result_is_stale():
            self.context.show_status_message(
                "ESP Analyzer: parameters changed; shown results are stale "
                "and cannot be exported as CSV. Click Calculate ESP to "
                "recompute. Cube export uses the current spacing/padding."
            )

    def calculate(self):
        """Start background ESP calculation."""
        if self.wfn is None:
            return
        self.follow_host()
        if self._hidden or not self._reload_if_rewritten():
            return
        self._cancel_worker()
        isovalue = self.isovalue_spin.value()
        spacing = self.spacing_spin.value()
        padding = self.padding_spin.value()

        worker = EspWorker(self.wfn, isovalue, spacing, padding, self)
        self._worker = worker
        self._sync_export_buttons()
        worker.progress.connect(self._on_progress)
        worker.succeeded.connect(self._on_succeeded)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(self._on_worker_finished)
        worker.finished.connect(worker.deleteLater)

        self._show_progress("Calculating electrostatic potential...")
        worker.start()

    def _show_progress(self, label):
        self._close_progress()
        progress = QProgressDialog(label, "Cancel", 0, 100, self)
        progress.setWindowTitle(PLUGIN_NAME)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(300)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.canceled.connect(self._cancel_worker)
        self._progress = progress

    def _close_progress(self):
        progress = self._progress
        self._progress = None
        if progress is not None:
            progress.blockSignals(True)
            progress.reset()
            progress.close()
            progress.deleteLater()

    def _cancel_worker(self):
        worker = self._worker
        self._worker = None
        if worker is not None:
            succeeded_slot = (
                self._on_cube_succeeded
                if isinstance(worker, CubeExportWorker)
                else self._on_succeeded
            )
            for signal, slot in (
                (worker.progress, self._on_progress),
                (worker.succeeded, succeeded_slot),
                (worker.failed, self._on_failed),
                (worker.finished, self._on_worker_finished),
                (worker.finished, worker.deleteLater),
            ):
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
            if worker.isRunning():
                worker.requestInterruption()
            if worker.isRunning() and not worker.wait(_CANCEL_WAIT):
                _abandon(worker)
            else:
                worker.deleteLater()
        self._close_progress()
        self._sync_export_buttons()

    def _on_progress(self, stage, percent):
        if self._worker is None or self.sender() is not self._worker:
            return
        if self._progress is not None:
            self._progress.setLabelText(stage)
            self._progress.setValue(percent)

    def _apply_result(self, result):
        self.result = result
        self._sync_export_buttons()
        self._sync_range_controls()
        self._populate_results()
        self._redraw()
        self.context.show_status_message(
            f"ESP Analyzer: V_min = {result['stats']['v_min_au']:.4f} a.u., "
            f"V_max = {result['stats']['v_max_au']:.4f} a.u."
        )
        self._mark_stale()

    def _on_succeeded(self, result):
        if self._worker is None or self.sender() is not self._worker:
            return
        self._apply_result(result)
        self.context.mark_project_modified()

    def _on_cube_succeeded(self, path):
        if self._worker is None or self.sender() is not self._worker:
            return
        self.context.show_status_message(f"Wrote {path}")

    def _on_failed(self, message):
        if self._worker is None or self.sender() is not self._worker:
            return
        QMessageBox.warning(self, PLUGIN_NAME, message)

    def _on_worker_finished(self):
        worker = self._worker
        if worker is None or self.sender() is not worker:
            return
        self._worker = None
        self._close_progress()
        self._sync_export_buttons()

    def _use_kcal(self):
        return self.units_combo.currentText() == "kcal/mol"

    def _scale(self):
        return HARTREE_TO_KCAL if self._use_kcal() else 1.0

    def _on_units_changed(self):
        use_kcal = self._use_kcal()
        new_scale = self._scale()
        factor = new_scale / self._last_scale
        self._last_scale = new_scale
        decimals = 2 if use_kcal else 4
        step = 1.0 if use_kcal else 0.01
        old_min = self.min_spin.value()
        old_max = self.max_spin.value()
        manual = self.range_combo.currentText() == "Manual"
        was = self._updating_range
        self._updating_range = True
        try:
            self.min_spin.setDecimals(decimals)
            self.max_spin.setDecimals(decimals)
            self.min_spin.setSingleStep(step)
            self.max_spin.setSingleStep(step)
            if manual:
                self.min_spin.setValue(old_min * factor)
                self.max_spin.setValue(old_max * factor)
        finally:
            self._updating_range = was
        self._sync_range_controls()
        self._redraw()

    def _on_range_mode_changed(self):
        manual = self.range_combo.currentText() == "Manual"
        self.min_spin.setEnabled(manual)
        self.max_spin.setEnabled(manual)
        if not manual:
            self._sync_range_controls()
        self._redraw()

    def _sync_range_controls(self):
        if self.result is None:
            return
        values = self.result["values_au"] * self._scale()
        mode = self.range_combo.currentText()
        if mode == "Symmetric":
            bound = float(np.max(np.abs(values)))
            low, high = -bound, bound
        elif mode == "Min-Max":
            low, high = float(values.min()), float(values.max())
        else:
            return
        if low == high:
            eps = 0.01 if self._use_kcal() else 1e-4
            low -= eps
            high += eps
        was = self._updating_range
        self._updating_range = True
        try:
            self.min_spin.setValue(low)
            self.max_spin.setValue(high)
        finally:
            self._updating_range = was

    def _electron_note(self):
        """A line for the summary if the file lacks electrons, else ""."""
        note = missing_electrons_note(self.wfn) if self.wfn is not None else ""
        return f"\n{note}" if note else ""

    def _bare_note(self):
        """A sentence about ECP ions that the surface does not enclose, or ""."""
        bare = self.result.get("bare_atoms") if self.result else None
        if not bare:
            return ""
        return (
            f"Warning: the surface does not enclose {atom_names(self.wfn, bare)}: the "
            "file holds (almost) no electrons there, only the charge left by the ECP. "
            "Area, V_max and the statistics are not those of the whole molecule. Use an "
            "all-electron basis set or a .wfx file with core density (EDF)."
        )

    def _update_summary(self):
        """Fill the summary with the state of the file or of the result."""
        if self.wfn is None:
            return
        text = self._load_text
        if self.result is not None:
            text = self._statistics_text()
            if self._bare_note():
                text += f"\n{self._bare_note()}"
            if self._result_is_stale():
                text += (
                    "\nThe parameters above were changed since. Click Calculate ESP to "
                    "use them."
                )
        if self._hidden:
            text = f"{self._hidden}\n{text}"
        self.summary_label.setText(text)

    def _statistics_text(self):
        stats = self.result["stats"]
        return (
            f"ρ = {self.result['isovalue']:g} a.u., spacing "
            f"{self.result['spacing']:g} Bohr, padding {self.result['padding']:g} Bohr\n"
            f"Area: {stats['area_ang2']:.2f} Å² "
            f"(+{stats['pos_area_ang2']:.2f} / -{stats['neg_area_ang2']:.2f})  |  "
            f"V_min: {stats['v_min_au']:.4f} a.u. ({stats['v_min_kcal']:.2f} kcal/mol)  |  "
            f"V_max: {stats['v_max_au']:.4f} a.u. ({stats['v_max_kcal']:.2f} kcal/mol)\n"
            f"V_mean: {stats['v_mean_au']:.4f} a.u.  |  "
            f"σ²_tot: {stats['sigma_tot_sq_au2']:.3e} a.u.²  |  "
            f"ν: {stats['nu']:.4f}  |  Π: {stats['pi_au']:.4f} a.u."
            f"{self._electron_note()}"
        )

    def _populate_results(self):
        if self.result is None:
            return
        extrema = self.result["extrema"]
        self._update_summary()
        self.table.setRowCount(len(extrema))
        for row, item in enumerate(extrema):
            cells = [
                item["kind"],
                f"{item['value_au']:.5f}",
                f"{item['value_kcal']:.2f}",
                f"{item['x_ang']:.3f}",
                f"{item['y_ang']:.3f}",
                f"{item['z_ang']:.3f}",
                item["nearest_atom"],
            ]
            for col, text in enumerate(cells):
                self.table.setItem(row, col, QTableWidgetItem(text))

    def _redraw(self):
        if self._updating_range or self.result is None or self.context.plotter is None:
            return
        if self._hidden or not self.is_shown():
            return
        plotter = self.context.plotter
        if self.show_surface_check.isChecked():
            values = self.result["values_au"] * self._scale()
            low, high = self.min_spin.value(), self.max_spin.value()
            if low >= high:
                eps = 0.01 if self._use_kcal() else 1e-4
                high = low + eps
            bar_title = view.BAR_TITLE_KCAL if self._use_kcal() else view.BAR_TITLE_AU
            fmt = "%.1f" if self._use_kcal() else "%.3f"
            view.draw_esp_surface(
                plotter,
                self.result["surface"],
                values,
                limits=(low, high),
                cmap=self.cmap_combo.currentText(),
                opacity=self.opacity_spin.value(),
                bar_title=bar_title,
                fmt=fmt,
                color_bar=self.bar_check.isChecked(),
                render=False,
            )
            self.soft_check.apply()
        else:
            view.clear_esp_surface(plotter)

        if self.show_extrema_check.isChecked():
            view.draw_extrema_markers(plotter, self.result["extrema"], render=False)
        else:
            view.clear_extrema_markers(plotter)

        plotter.render()

    def export_results(self):
        if self._in_file_dialog:
            return
        if self._worker is not None:
            self.context.show_status_message(
                "ESP Analyzer: calculation in progress; CSV export is "
                "available when it finishes."
            )
            return
        if self.result is None or self._result_is_stale():
            if self._result_is_stale():
                self._mark_stale()
            return
        result = self.result
        source_path = self.path
        default_dir = os.path.dirname(source_path) if source_path else ""
        self._in_file_dialog = True
        try:
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Export ESP Results",
                os.path.join(default_dir, "esp_results.csv"),
                "CSV files (*.csv);;All files (*)",
            )
        finally:
            self._in_file_dialog = False
        if (
            not path
            or not self.isVisible()
            or self._worker is not None
            or self.result is not result
            or self._result_is_stale()
        ):
            return
        try:
            export_csv(
                path,
                result["stats"],
                result["extrema"],
                os.path.basename(source_path),
                parameters=(
                    ("Isovalue (rho)", f"{result['isovalue']:g}", "a.u."),
                    ("Grid spacing", f"{result['spacing']:g}", "Bohr"),
                    ("Padding", f"{result['padding']:g}", "Bohr"),
                    ("Plugin version", PLUGIN_VERSION, ""),
                ),
                notes=[
                    note
                    for note in (self._electron_note().strip(), self._bare_note())
                    if note
                ],
            )
        except OSError as exc:
            QMessageBox.warning(self, PLUGIN_NAME, str(exc))
            return
        self.context.show_status_message(f"Wrote {path}")

    def export_cube(self, kind="esp"):
        """Export the ESP or electron-density 3D grid as a Gaussian .cube file.

        The grid is recomputed with the current spacing/padding, so a stale
        surface result does not block this. A running worker does: starting
        a cube export must never silently cancel a calculation.
        """
        if self._in_file_dialog:
            return
        if self.wfn is None:
            return
        if self._worker is not None:
            self.context.show_status_message(
                "ESP Analyzer: calculation in progress; cube export is "
                "available when it finishes."
            )
            return
        self.follow_host()
        if self._hidden or not self._reload_if_rewritten():
            return
        wfn = self.wfn
        source_path = self.path
        default_dir = os.path.dirname(source_path) if source_path else ""
        stem = (
            os.path.splitext(os.path.basename(source_path))[0]
            if source_path
            else "molecule"
        )
        self._in_file_dialog = True
        try:
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Export ESP Cube" if kind == "esp" else "Export Electron Density Cube",
                os.path.join(default_dir, f"{stem}_{kind}.cube"),
                "Gaussian cube files (*.cube)",
            )
        finally:
            self._in_file_dialog = False
        if not path or not self.isVisible() or self.wfn is not wfn:
            return
        if self._worker is not None:
            self.context.show_status_message(
                "ESP Analyzer: calculation in progress; cube export is "
                "available when it finishes."
            )
            return
        worker = CubeExportWorker(
            path,
            wfn,
            self.spacing_spin.value(),
            self.padding_spin.value(),
            kind=kind,
            source_name=os.path.basename(source_path),
            parent=self,
        )
        self._worker = worker
        self._sync_export_buttons()
        worker.progress.connect(self._on_progress)
        worker.succeeded.connect(self._on_cube_succeeded)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(self._on_worker_finished)
        worker.finished.connect(worker.deleteLater)
        self._show_progress(
            "Exporting ESP cube..."
            if kind == "esp"
            else "Exporting electron-density cube..."
        )
        worker.start()

    def state_for_project(self):
        """Serializable state for MoleditPy project files."""
        if not self.isVisible() or not self.path or not self.is_shown():
            return {}
        if self.newer_file:  # the document is that of another file
            return {}
        return {"wfn": self.path, **self._options()}

    def _options(self):
        return {
            "isovalue": self.isovalue_spin.value(),
            "spacing": self.spacing_spin.value(),
            "padding": self.padding_spin.value(),
            "units": self.units_combo.currentText(),
            "cmap": self.cmap_combo.currentText(),
            "opacity": self.opacity_spin.value(),
            "range": self.range_combo.currentText(),
            "range_min": self.min_spin.value(),
            "range_max": self.max_spin.value(),
            "show_surface": self.show_surface_check.isChecked(),
            "show_extrema": self.show_extrema_check.isChecked(),
        }

    def restore(self, path, state):
        """Restore saved project settings and load *path*."""
        if not self.load_file(path, load_molecule=False):
            return False
        if isinstance(state, dict):
            self._take_options(state)
            self._sync_range_controls()
            self._mark_stale()
            self._redraw()
        return True

    def _take_options(self, state):
        """Use the settings of a project or result file."""
        if state:
            was = self._updating_range
            self._updating_range = True
            try:
                # Units and mode first: they set the decimals and enable the limits.
                if state.get("units") in ("a.u.", "kcal/mol"):
                    self.units_combo.setCurrentText(state["units"])
                if state.get("range") in ("Symmetric", "Min-Max", "Manual"):
                    self.range_combo.setCurrentText(state["range"])
                for key, check in (
                    ("show_surface", self.show_surface_check),
                    ("show_extrema", self.show_extrema_check),
                ):
                    if isinstance(state.get(key), bool):
                        check.setChecked(state[key])
                for key, spin in (
                    ("isovalue", self.isovalue_spin),
                    ("spacing", self.spacing_spin),
                    ("padding", self.padding_spin),
                    ("opacity", self.opacity_spin),
                    ("range_min", self.min_spin),
                    ("range_max", self.max_spin),
                ):
                    if key in state:
                        raw = state[key]
                        if isinstance(raw, bool):
                            continue
                        try:
                            val = float(raw)
                        except (TypeError, ValueError):
                            continue
                        if math.isfinite(val):
                            spin.setValue(val)
                if state.get("cmap") in view.COLORMAPS:
                    self.cmap_combo.setCurrentText(state["cmap"])
            finally:
                self._updating_range = was

    def reject(self):
        if self._closing:
            super().reject()
            return
        self.close()
        if self.isVisible():
            super().reject()

    def closeEvent(self, event):
        self._closing = True
        try:
            self.timer.stop()
            self._cancel_worker()
            self.soft_check.reset()
            try:
                view.clear_all(self.context.plotter)
            except RuntimeError:
                _LOG.debug("ESP Analyzer: plotter already torn down on close")
            super().closeEvent(event)
        finally:
            self._closing = False
