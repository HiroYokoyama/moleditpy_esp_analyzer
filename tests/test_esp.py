"""Quantitative verification of exact ESP evaluation and surface analysis."""

from __future__ import annotations

import gzip
import math
import os

import numpy as np
import pytest

from esp_analyzer.esp import (
    ElectrostaticPotential,
    _boys_table,
    boys,
    missing_electrons_note,
    validate_wavefunction,
)
from esp_analyzer.surface import (
    HARTREE_TO_KCAL,
    build_density_surface,
    compute_surface_statistics,
    find_surface_extrema,
    outside_cores,
)
from esp_analyzer.wavefunction import (
    BOHR_TO_ANGSTROM,
    Wavefunction,
    WfnError,
    parse_wfn,
    read_wfn,
)

SAMPLES = os.path.join(os.path.dirname(__file__), "sample_outputs")


def test_capital_label_of_an_ecp_atom_from_gamess():
    """GAMESS, BiH3, RHF/SBKJC: "BI" with charge 5 is bismuth, not boron."""
    wfn = read_wfn(os.path.join(SAMPLES, "gamess_bih3_sbkjc.wfn"))
    assert wfn.symbols == ["Bi", "H", "H", "H"]
    assert wfn.missing_cores() == [0]


def test_boys_function_exact_values():
    """F_m(0) = 1/(2m+1), F_0(t) = 0.5*sqrt(pi/t)*erf(sqrt(t)), and large-t continuity."""
    order = 8
    table = _boys_table(order)

    # t = 0
    f0 = boys(order, np.array([0.0]), table)[:, 0]
    expected_zero = np.array([1.0 / (2 * m + 1) for m in range(order + 1)])
    np.testing.assert_allclose(f0, expected_zero, rtol=1e-13, atol=1e-14)

    # Moderate and large t
    t_vals = np.array([1e-6, 0.05, 0.5, 2.5, 15.0, 39.99, 40.01, 100.0])
    f_vals = boys(order, t_vals, table)
    expected_f0 = np.array(
        [0.5 * math.sqrt(math.pi / t) * math.erf(math.sqrt(t)) for t in t_vals]
    )
    np.testing.assert_allclose(f_vals[0], expected_f0, rtol=1e-12, atol=1e-14)

    # Continuity across _LARGE_T = 40.0
    assert abs(f_vals[0, 5] - f_vals[0, 6]) < 1e-4
    assert abs(f_vals[order, 5] - f_vals[order, 6]) < 1e-10


def test_analytic_1s_gaussian_hydrogen():
    """Single normalized 1s Gaussian: V(r) = 1/r - erf(sqrt(2*alpha)*r)/r."""
    alpha = 0.5
    norm = (2.0 * alpha / math.pi) ** 0.75
    wfn = Wavefunction(
        symbols=["H"],
        coords=[[0.0, 0.0, 0.0]],
        charges=[1.0],
        centers=[0],
        types=[1],  # s
        exponents=[alpha],
        coefficients=[[norm]],
        occ=[1.0],
    )
    esp = ElectrostaticPotential(wfn)
    radii = np.array([0.1, 0.5, 1.0, 2.5, 5.0, 12.0])
    points = np.column_stack([radii, np.zeros_like(radii), np.zeros_like(radii)])
    values = esp.evaluate(points)
    expected = np.array(
        [1.0 / r - math.erf(math.sqrt(2.0 * alpha) * r) / r for r in radii]
    )
    np.testing.assert_allclose(values, expected, rtol=1e-11, atol=1e-12)

    # Electronic potential at the origin (zero nuclear charge) = -2*sqrt(2*alpha/pi)
    wfn_el = Wavefunction(
        symbols=["H"],
        coords=[[0.0, 0.0, 0.0]],
        charges=[0.0],
        centers=[0],
        types=[1],
        exponents=[alpha],
        coefficients=[[norm]],
        occ=[1.0],
    )
    v_origin = ElectrostaticPotential(wfn_el).evaluate([[0.0, 0.0, 0.0]])[0]
    np.testing.assert_allclose(
        v_origin, -2.0 * math.sqrt(2.0 * alpha / math.pi), rtol=1e-12
    )


def _numerical_laplacian(esp, point, h=1e-4):
    """Central-difference Laplacian of V(r) at *point* (Bohr)."""
    p = np.asarray(point, dtype=float)
    stencil = np.array(
        [
            p,
            p + [h, 0, 0],
            p - [h, 0, 0],
            p + [0, h, 0],
            p - [0, h, 0],
            p + [0, 0, h],
            p - [0, 0, h],
        ]
    )
    vals = esp.evaluate(stencil)
    return float((vals[1:].sum() - 6.0 * vals[0]) / (h * h))


@pytest.mark.parametrize("filename", ["h2o_631gd.wfn", "benzene.wfn"])
def test_poisson_equation_on_real_wavefunctions(filename):
    """Away from nuclei, exact V = V_nuc - V_el satisfies nabla^2 V(r) = 4*pi*rho(r)."""
    wfn = read_wfn(os.path.join(SAMPLES, filename))
    esp = ElectrostaticPotential(wfn)
    # Pick off-nuclear test points
    probe_points = np.array(
        [
            [0.6, 0.7, 0.8],
            [-0.5, 1.1, -0.4],
            [1.3, -0.9, 0.5],
        ]
    )
    rho = wfn.density(probe_points)
    for pt, r_val in zip(probe_points, rho):
        lap_v = _numerical_laplacian(esp, pt, h=1e-4)
        np.testing.assert_allclose(lap_v, 4.0 * math.pi * r_val, rtol=1e-4, atol=1e-6)


def test_h2o_far_field_dipole_and_surface():
    """H2O 6-31G(d): far-field V(R) matches exact dipole and surface has expected polarity."""
    wfn = read_wfn(os.path.join(SAMPLES, "h2o_631gd.wfn"))
    esp = ElectrostaticPotential(wfn)

    # Compute exact wavefunction dipole moment numerically via 3D Gauss-Hermite?
    # Even simpler: verify 1/R^2 scaling and orientation along molecular dipole axis.
    o_coord = wfn.coords[0]
    h_mid = 0.5 * (wfn.coords[1] + wfn.coords[2])
    axis = h_mid - o_coord
    axis = axis / np.linalg.norm(axis)

    r1, r2 = 40.0, 80.0
    v_pos_1, v_neg_1, v_pos_2 = esp.evaluate(
        np.array([o_coord + r1 * axis, o_coord - r1 * axis, o_coord + r2 * axis])
    )
    # Positive on H side, negative on O lone-pair side
    assert v_pos_1 > 0.0
    assert v_neg_1 < 0.0
    # Dipole decay: V(r1) / V(r2) ~ (r2 / r1)^2 = 4.0
    np.testing.assert_allclose(v_pos_1 / v_pos_2, (r2 / r1) ** 2, rtol=2e-2)
    # Dipole magnitude |mu| ~ R^2 * V(R) for H2O/6-31G(d) is ~0.85 a.u. (~2.1-2.2 Debye)
    mu_est = r2 * r2 * v_pos_2
    assert 0.65 < mu_est < 1.05

    # Density isosurface at rho = 0.001 a.u.
    pv = pytest.importorskip("pyvista")
    assert pv is not None
    surface = build_density_surface(wfn, isovalue=0.001, spacing=0.35, padding=5.0)
    assert surface is not None and surface.n_points > 100
    pts_bohr = np.asarray(surface.points, dtype=float) / 0.529177210903
    vals = esp.evaluate(pts_bohr, workers=2)
    stats = compute_surface_statistics(surface, vals)

    # H2O at rho=0.001 a.u.: V_min ~ -0.08 to -0.05 a.u. (-50 to -30 kcal/mol),
    # V_max ~ +0.06 to +0.10 a.u. (+35 to +65 kcal/mol)
    assert -0.12 < stats["v_min_au"] < -0.04
    assert 0.04 < stats["v_max_au"] < 0.14
    assert stats["area_ang2"] > 20.0
    assert stats["pos_area_ang2"] > 0.0
    assert stats["neg_area_ang2"] > 0.0
    assert 0.0 < stats["nu"] <= 0.25

    extrema = find_surface_extrema(surface, vals, wfn=wfn)
    kinds = {e["kind"] for e in extrema}
    assert kinds == {"Max", "Min"}
    assert any(e["nearest_atom"].startswith("O") for e in extrema if e["kind"] == "Min")
    assert any(e["nearest_atom"].startswith("H") for e in extrema if e["kind"] == "Max")


def test_benzene_symmetry_and_pi_cloud():
    """Benzene: negative ESP above/below the pi ring and 6-fold symmetry."""
    wfn = read_wfn(os.path.join(SAMPLES, "benzene.wfn"))
    esp = ElectrostaticPotential(wfn)
    center = wfn.coords.mean(axis=0)
    # Normal to the ring plane from first two C-C vectors
    v1 = wfn.coords[1] - wfn.coords[0]
    v2 = wfn.coords[2] - wfn.coords[0]
    normal = np.cross(v1, v2)
    normal = normal / np.linalg.norm(normal)

    # Above and below ring center at 3.5 Bohr: negative pi-cloud potential, symmetric
    above, below = esp.evaluate([center + 3.5 * normal, center - 3.5 * normal])
    assert above < -0.015
    np.testing.assert_allclose(above, below, rtol=1e-6, atol=1e-7)

    # Points 2.0 Bohr radially outside each H atom should be positive and equivalent
    h_indices = [i for i, sym in enumerate(wfn.symbols) if sym == "H"]
    assert len(h_indices) == 6
    h_probes = []
    for idx in h_indices:
        radial = wfn.coords[idx] - center
        radial = radial / np.linalg.norm(radial)
        h_probes.append(wfn.coords[idx] + 2.0 * radial)
    h_vals = esp.evaluate(h_probes)
    assert (h_vals > 0.01).all()
    np.testing.assert_allclose(h_vals, h_vals[0], rtol=1e-4, atol=1e-5)


def test_wfx_edf_core_density_neutrality():
    """HI LANL2DZ .wfx with EDF core density: neutral molecule decays as O(1/R^2), not O(1/R)."""
    wfn = read_wfn(os.path.join(SAMPLES, "gaussian_hi_lanl2dz.wfx"))
    assert len(wfn.core_coefficients) > 0

    esp = ElectrostaticPotential(wfn)
    # Full nuclear charges (1 + 53 = 54) match all_electrons (8 valence + 46 EDF core)
    assert abs(esp.charges.sum() - wfn.all_electrons) < 1e-2
    # At R = 60 Bohr, monopole error from missing 46 core electrons would be 46/60 = 0.77 a.u.!
    # With EDF + full nuclear charge, |V(60 Bohr)| must be tiny (< 0.002 a.u.).
    far_point = wfn.coords.mean(axis=0) + np.array([60.0, 0.0, 0.0])
    v_far = float(esp.evaluate([far_point])[0])
    assert abs(v_far) < 2e-3

    # Poisson's equation also holds on the EDF wavefunction
    probe = wfn.coords[1] + np.array([0.8, 0.5, 0.4])
    lap_v = _numerical_laplacian(esp, probe, h=1e-4)
    rho = float(wfn.density([probe])[0])
    np.testing.assert_allclose(lap_v, 4.0 * math.pi * rho, rtol=1e-4, atol=1e-6)


def test_water_dimer_and_cancellation():
    """Water dimer evaluation and cooperative cancellation callbacks."""
    wfn = read_wfn(os.path.join(SAMPLES, "water_dimer.wfn"))
    with pytest.raises(InterruptedError):
        ElectrostaticPotential(wfn, stop=lambda: True)

    esp = ElectrostaticPotential(wfn)
    pts = np.zeros((2500, 3))
    pts[:, 0] = np.linspace(5.0, 15.0, 2500)
    assert esp.evaluate(pts, progress=lambda _f: False) is None
    assert len(esp.evaluate(np.zeros((0, 3)))) == 0


def test_outside_cores_helper():
    """Enclosed core shell inside _CORE_RADIUS is removed while outer surface stays."""
    # Outer cube vertices (region 0) + tiny inner shell around origin (region 1)
    outer = np.array(
        [
            [-2, -2, -2],
            [2, -2, -2],
            [-2, 2, -2],
            [2, 2, -2],
            [-2, -2, 2],
            [2, -2, 2],
            [-2, 2, 2],
            [2, 2, 2],
        ],
        dtype=float,
    )
    inner = np.array(
        [
            [-0.1, -0.1, -0.1],
            [0.1, 0.1, 0.1],
        ],
        dtype=float,
    )
    pts = np.vstack([outer, inner])
    region = np.array([0] * len(outer) + [1] * len(inner))
    keep = outside_cores(pts, region, coords=[[0.0, 0.0, 0.0]])
    assert keep[: len(outer)].all()
    assert not keep[len(outer) :].any()
    assert HARTREE_TO_KCAL == pytest.approx(627.509474, rel=1e-6)


def test_inner_wall_of_a_cage_round_an_ecp_ion_is_kept():
    """Only the density hole of the missing core is left out, not the wall of the cage."""
    pv = pytest.importorskip("pyvista")

    class Ion:
        """Shell of an ECP ion (peak at 1.2 bohr) in a spherical cage of 7 bohr."""

        coords = np.zeros((1, 3))

        def missing_cores(self):
            return [0]

        def density(self, points):
            r = np.linalg.norm(points, axis=1)
            shell = 0.15 * (r / 1.2) ** 2 * np.exp(1.0 - (r / 1.2) ** 2)
            return shell + 0.3 * np.exp(-2.0 * (r - 7.0) ** 2)

        def gradient(self, points):
            r = np.linalg.norm(points, axis=1)
            unit = points / np.maximum(r, 1e-9)[:, None]
            slope = (self.density(points + 1e-5 * unit) - self.density(points)) / 1e-5
            return self.density(points), slope[:, None] * unit

    iso = 0.01
    low = -10.0
    n = 101
    axis = low + 0.2 * np.arange(n)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    rho = Ion().density(np.stack([x, y, z], axis=-1).reshape(-1, 3)).reshape(n, n, n)
    grid = pv.ImageData(
        dimensions=(n,) * 3,
        spacing=(0.2 * BOHR_TO_ANGSTROM,) * 3,
        origin=(low * BOHR_TO_ANGSTROM,) * 3,
    )
    grid.point_data["rho"] = rho.ravel(order="F")
    parts = grid.contour([iso], scalars="rho").connectivity()
    radius = np.linalg.norm(parts.points, axis=1) / BOHR_TO_ANGSTROM
    region = np.asarray(parts.point_data["RegionId"])
    assert len(np.unique(region)) == 4  # hole, ion, inner wall, outer wall
    keep = outside_cores(
        np.asarray(parts.points, dtype=float),
        region,
        [[0.0, 0.0, 0.0]],
        wfn=Ion(),
        isovalue=iso,
        faces=np.asarray(parts.faces).reshape(-1, 4)[:, 1:],
    )
    assert not keep[radius < 0.8].any()
    assert keep[radius > 0.8].all()


def test_benzene_and_water_surface_extrema_no_ripples():
    """Radius-based extrema detection gives 6 Max / 2 Min for benzene and 2 Max / 1 Min for H2O."""
    pytest.importorskip("pyvista")
    from esp_analyzer.surface import build_density_surface, find_surface_extrema
    from esp_analyzer.wavefunction import BOHR_TO_ANGSTROM

    benzene = read_wfn(os.path.join(SAMPLES, "benzene.wfn"))
    surf_b = build_density_surface(benzene, isovalue=0.001, spacing=0.25)
    vals_b = ElectrostaticPotential(benzene).evaluate(surf_b.points / BOHR_TO_ANGSTROM)
    ext_b = find_surface_extrema(surf_b, vals_b, wfn=benzene)
    max_b = [e for e in ext_b if e["kind"] == "Max"]
    min_b = [e for e in ext_b if e["kind"] == "Min"]
    assert len(max_b) == 6 and all(e["value_au"] > 0.02 for e in max_b)
    assert len(min_b) == 2 and all(e["value_au"] < -0.03 for e in min_b)

    h2o = read_wfn(os.path.join(SAMPLES, "h2o_631gd.wfn"))
    surf_w = build_density_surface(h2o, isovalue=0.001, spacing=0.25)
    vals_w = ElectrostaticPotential(h2o).evaluate(surf_w.points / BOHR_TO_ANGSTROM)
    ext_w = find_surface_extrema(surf_w, vals_w, wfn=h2o)
    max_w = [e for e in ext_w if e["kind"] == "Max"]
    min_w = [e for e in ext_w if e["kind"] == "Min"]
    assert len(max_w) == 2 and len(min_w) == 1


def test_ghost_atom_and_g_primitive_poisson():
    """Ghost atom (Z=0) with g-type Cartesian primitive satisfies Poisson's equation."""
    # Two primitives: s on center 0 (Z=0 ghost) and g (type 21: x^4) on center 1 (Z=0)
    wfn = Wavefunction(
        symbols=["Bq", "Bq"],
        coords=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
        charges=[0.0, 0.0],
        centers=[0, 1],
        types=[1, 21],
        exponents=[0.4, 0.35],
        coefficients=[[0.5, 0.3]],
        occ=[2.0],
    )
    esp = ElectrostaticPotential(wfn)
    probe = np.array([1.2, 0.6, -0.5])
    lap_v = _numerical_laplacian(esp, probe, h=1e-4)
    rho = float(wfn.density([probe])[0])
    np.testing.assert_allclose(lap_v, 4.0 * math.pi * rho, rtol=1e-4, atol=1e-6)


def test_surface_statistics_and_extrema_edge_cases():
    """All-positive/negative, degenerate triangles, quad meshes, constant and coarse surfaces."""
    pv = pytest.importorskip("pyvista")

    # Quad mesh (Cube) should be auto-triangulated
    cube = pv.Cube()
    assert not cube.is_all_triangles
    pos_vals = np.full(cube.n_points, 0.05)
    stats_pos = compute_surface_statistics(cube, pos_vals)
    assert stats_pos["pos_area_ang2"] == pytest.approx(stats_pos["area_ang2"])
    assert stats_pos["neg_area_ang2"] == 0.0
    assert stats_pos["v_neg_mean_au"] == 0.0
    assert stats_pos["nu"] == 0.0
    # Constant surface has no extrema
    assert find_surface_extrema(cube, pos_vals) == []

    # All-negative surface
    neg_vals = np.full(cube.n_points, -0.04)
    stats_neg = compute_surface_statistics(cube, neg_vals)
    assert stats_neg["pos_area_ang2"] == 0.0
    assert stats_neg["neg_area_ang2"] == pytest.approx(stats_neg["area_ang2"])
    assert stats_neg["v_pos_mean_au"] == 0.0

    # Degenerate zero-area triangle
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    faces = np.array([3, 0, 1, 2])
    degen = pv.PolyData(pts, faces)
    stats_degen = compute_surface_statistics(degen, np.array([-0.1, 0.0, 0.2]))
    assert stats_degen["area_ang2"] == 0.0
    assert math.isfinite(stats_degen["v_mean_au"])

    # Coarse mesh where merge_radius=0 or larger than spacing still finds true max/min
    sphere = pv.Sphere(radius=3.0, theta_resolution=8, phi_resolution=8)
    z_vals = np.asarray(sphere.points[:, 2], dtype=float)
    ext_zero_r = find_surface_extrema(sphere, z_vals, merge_radius=0.0)
    assert {e["kind"] for e in ext_zero_r} == {"Max", "Min"}
    ext_small_r = find_surface_extrema(sphere, z_vals, merge_radius=0.2)
    assert {e["kind"] for e in ext_small_r} == {"Max", "Min"}

    # Empty wavefunction returns None
    empty_wfn = Wavefunction([], np.zeros((0, 3)), [], [], [], [], np.zeros((0, 0)), [])
    assert build_density_surface(empty_wfn) is None


@pytest.mark.parametrize("kind", ["esp", "density"])
def test_gaussian_cube_export(tmp_path, kind):
    """Gaussian .cube writer outputs valid Bohr header, 6-per-line layout, and exact values."""
    from esp_analyzer.cube import export_gaussian_cube

    wfn = read_wfn(os.path.join(SAMPLES, "h2o_631gd.wfn"))
    out = tmp_path / f"h2o_{kind}.cube"
    ok = export_gaussian_cube(
        str(out), wfn, spacing=1.2, padding=2.0, kind=kind, source_name="h2o_631gd.wfn"
    )
    assert ok is True
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) > 10
    assert "h2o_631gd.wfn" in lines[1]

    n_atoms, ox, oy, oz = lines[2].split()
    assert int(n_atoms) == len(wfn.symbols)
    origin = np.array([float(ox), float(oy), float(oz)])

    nx, dx, _, _ = lines[3].split()
    ny, _, dy, _ = lines[4].split()
    nz, _, _, dz = lines[5].split()
    nx, ny, nz = int(nx), int(ny), int(nz)
    spacing = np.array([float(dx), float(dy), float(dz)])
    np.testing.assert_allclose(spacing, [1.2, 1.2, 1.2], atol=1e-6)

    # Atom lines
    atom_lines = lines[6 : 6 + len(wfn.symbols)]
    assert int(atom_lines[0].split()[0]) == 8  # Oxygen

    # Data lines: at most 6 values per line
    data_lines = lines[6 + len(wfn.symbols) :]
    values = []
    for line in data_lines:
        tokens = line.split()
        assert 1 <= len(tokens) <= 6
        values.extend(float(t) for t in tokens)
    assert len(values) == nx * ny * nz
    grid = np.array(values).reshape(nx, ny, nz)

    # Spot-check (ix, iy, iz) = (1, 2, 1) against direct evaluation
    ix, iy, iz = 1, min(2, ny - 1), 1
    pt = origin + np.array([ix, iy, iz]) * spacing
    if kind == "esp":
        expected = float(ElectrostaticPotential(wfn).evaluate([pt])[0])
    else:
        expected = float(wfn.density([pt])[0])
    np.testing.assert_allclose(grid[ix, iy, iz], expected, rtol=1e-4, atol=1e-5)

    # Cancellation via progress returns False
    cancelled = tmp_path / f"cancelled_{kind}.cube"
    assert (
        export_gaussian_cube(
            str(cancelled),
            wfn,
            spacing=1.2,
            padding=2.0,
            kind=kind,
            progress=lambda _f: False,
        )
        is False
    )


def test_invalid_wavefunction_values_rejected():
    """Non-positive exponents / negative occupations must not silently skew ESP."""
    base = {
        "symbols": ["H"],
        "coords": [[0.0, 0.0, 0.0]],
        "charges": [1.0],
        "centers": [0],
        "types": [1],
        "exponents": [0.5],
        "coefficients": [[0.7]],
        "occ": [1.0],
    }
    # Validation lives outside the shared canonical reader: it runs on the
    # loaded object (GUI load path and ElectrostaticPotential construction).
    for change in (
        {"exponents": [0.0]},
        {"exponents": [-0.5]},
        {"occ": [-1.0]},
        {"centers": [1]},
        {"coefficients": [[float("inf")]]},
    ):
        wfn = Wavefunction(**{**base, **change})
        with pytest.raises(WfnError):
            validate_wavefunction(wfn)
        with pytest.raises(WfnError):
            ElectrostaticPotential(wfn)
    # Out-of-range type numbers fail inside the reader (IndexError), which
    # the GUI load path presents as a clean "beyond g" message.
    with pytest.raises(IndexError):
        Wavefunction(**{**base, "types": [36]})

    # Shape mismatches / empty orbital data: Wavefunction rejects them on
    # construction, and validate_wavefunction / ElectrostaticPotential reject
    # mutated objects with a clean WfnError (no IndexError or silent ignore).
    for attr, bad_val in (
        ("coefficients", np.asarray([[0.7, 0.1]], dtype=float)),
        ("coefficients", np.zeros((0, 1))),
        ("coefficients", np.zeros((1, 0))),
        ("occupations", np.asarray([], dtype=float)),
        ("occupations", np.asarray([1.0, 1.0], dtype=float)),
    ):
        kw_key = "occ" if attr == "occupations" else attr
        with pytest.raises(ValueError):
            Wavefunction(**{**base, kw_key: bad_val})
        wfn = Wavefunction(**base)
        setattr(wfn, attr, bad_val)
        with pytest.raises(WfnError):
            validate_wavefunction(wfn)
        with pytest.raises(WfnError):
            ElectrostaticPotential(wfn)

    # EDF core density is validated too (outside the canonical reader).
    for centers, exponents, coefficients in (
        ([0], [-1.0], [0.5]),
        ([0], [0.0], [0.5]),
        ([0], [float("nan")], [0.5]),
        ([0], [1.0], [float("inf")]),
        ([1], [1.0], [0.5]),
        ([-1], [1.0], [0.5]),
        ([0, 0], [1.0], [0.5, 0.5]),
    ):
        wfn = Wavefunction(**base)
        wfn.core_centers = np.asarray(centers, dtype=int)
        wfn.core_exponents = np.asarray(exponents, dtype=float)
        wfn.core_coefficients = np.asarray(coefficients, dtype=float)
        with pytest.raises(WfnError):
            validate_wavefunction(wfn)
        with pytest.raises(WfnError):
            ElectrostaticPotential(wfn)


def test_nonfinite_grid_parameters_rejected(tmp_path):
    """NaN/inf spacing, padding, isovalue, merge_radius must not slip through."""
    from esp_analyzer.cube import export_gaussian_cube

    wfn = Wavefunction(["H"], [[0, 0, 0]], [1], [0], [1], [0.5], [[0.7]], [1])
    for kwargs in (
        {"spacing": float("nan")},
        {"spacing": float("inf")},
        {"padding": float("nan")},
        {"padding": float("inf")},
    ):
        with pytest.raises(ValueError):
            export_gaussian_cube(str(tmp_path / "x.cube"), wfn, **kwargs)
        with pytest.raises(ValueError):
            build_density_surface(wfn, **kwargs)
    with pytest.raises(ValueError):
        build_density_surface(wfn, isovalue=float("nan"))

    pv = pytest.importorskip("pyvista")
    sphere = pv.Sphere(radius=3.0, theta_resolution=8, phi_resolution=8)
    values = np.asarray(sphere.points[:, 2], dtype=float)
    for radius in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError):
            find_surface_extrema(sphere, values, merge_radius=radius)
    bad = values.copy()
    bad[0] = float("nan")
    with pytest.raises(ValueError):
        find_surface_extrema(sphere, bad)


def test_cube_writer_rejects_nonfinite_data(tmp_path):
    """write_gaussian_cube rejects non-finite arrays without creating a file."""
    from esp_analyzer.cube import write_gaussian_cube

    wfn = Wavefunction(["H"], [[0, 0, 0]], [1], [0], [1], [0.5], [[0.7]], [1])
    for bad_val in (float("inf"), float("nan")):
        out = tmp_path / f"bad_{bad_val}.cube"
        arr = np.zeros((2, 2, 2), dtype=float)
        arr[0, 0, 0] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            write_gaussian_cube(str(out), wfn, arr, [0.0, 0.0, 0.0], 0.5)
        assert not out.exists()


def test_cube_export_avoids_nuclear_singularities(tmp_path):
    """Default ESP cube export shifts off nuclei: no +inf crash and no 1e15 spike."""
    from esp_analyzer.cube import _choose_grid_origin, export_gaussian_cube

    # Check origin clearance across standard spacings for all affected fixtures
    for fname in ("h2o_631gd.wfn", "cubane.wfn", "gaussian_hi_lanl2dz.wfx"):
        wfn = read_wfn(os.path.join(SAMPLES, fname))
        for sp in (0.50, 0.25, 0.20, 0.15, 0.10):
            base_low = wfn.coords.min(axis=0) - 6.0
            origin = _choose_grid_origin(base_low, sp, wfn.coords)
            assert (origin <= base_low + 1e-12).all()
            frac = (wfn.coords - origin) / sp
            min_dist = float(np.linalg.norm(frac - np.rint(frac), axis=1).min()) * sp
            assert min_dist >= 0.1 * sp, (fname, sp, min_dist)

    # Full ESP cube exports on default/integer-multiple spacing & padding
    cases = [
        (
            "single_H",
            Wavefunction(["H"], [[0, 0, 0]], [1], [0], [1], [0.5], [[0.7]], [1]),
            0.25,
            2.0,
        ),
        ("h2o_631gd.wfn", None, 0.25, 6.0),
        ("gaussian_hi_lanl2dz.wfx", None, 0.25, 6.0),
        ("cubane.wfn", None, 0.50, 2.0),
    ]
    for label, wfn, sp, pad in cases:
        if wfn is None:
            wfn = read_wfn(os.path.join(SAMPLES, label))
        out = tmp_path / f"{label}.cube"
        ok = export_gaussian_cube(
            str(out), wfn, spacing=sp, padding=pad, kind="esp", workers=2
        )
        assert ok is True
        lines = out.read_text(encoding="utf-8").splitlines()
        n_atoms = int(lines[2].split()[0])
        vals = np.array(
            [float(tok) for line in lines[6 + n_atoms :] for tok in line.split()]
        )
        assert np.isfinite(vals).all(), label
        assert vals.max() < 500.0, (label, vals.max())


def test_cube_negative_three_digit_exponent_token_separation(tmp_path):
    """Values like -1.23456E-120 stay whitespace-separated from preceding tokens."""
    from esp_analyzer.cube import write_gaussian_cube

    wfn = Wavefunction(["H"], [[0, 0, 0]], [1], [0], [1], [0.5], [[0.7]], [1])
    arr = np.array(
        [[[1.23456e-120, -1.23456e-120, -9.87654e-250, -1.0e-100, 0.0, -2.5e-150]]],
        dtype=float,
    )
    out = tmp_path / "tiny_exp.cube"
    write_gaussian_cube(str(out), wfn, arr, [-1.0, -1.0, -1.0], 0.5)
    lines = out.read_text(encoding="utf-8").splitlines()
    data_line = lines[7]
    tokens = data_line.split()
    assert len(tokens) == 6
    parsed = np.array([float(t) for t in tokens])
    np.testing.assert_allclose(parsed, arr.ravel(), rtol=1e-5, atol=0.0)


def test_cube_ecp_edf_atom_charges_consistent(tmp_path):
    """ESP and density cubes for ECP+EDF .wfx write consistent full nuclear charges."""
    from esp_analyzer.cube import export_gaussian_cube

    wfn = read_wfn(os.path.join(SAMPLES, "gaussian_hi_lanl2dz.wfx"))
    esp_cube = tmp_path / "hi_esp.cube"
    rho_cube = tmp_path / "hi_rho.cube"
    assert export_gaussian_cube(
        str(esp_cube), wfn, spacing=1.0, padding=2.0, kind="esp"
    )
    assert export_gaussian_cube(
        str(rho_cube), wfn, spacing=1.0, padding=2.0, kind="density"
    )
    esp_lines = esp_cube.read_text(encoding="utf-8").splitlines()
    rho_lines = rho_cube.read_text(encoding="utf-8").splitlines()
    # Grid header (origin + voxel axes) and atom lines must match identically
    assert esp_lines[2:8] == rho_lines[2:8]
    # Iodine atom line should carry full nuclear charge 53.0
    i_tokens = rho_lines[7].split()
    assert int(i_tokens[0]) == 53
    assert float(i_tokens[1]) == pytest.approx(53.0, abs=1e-2)


def test_outer_surface_non_triangulated_mesh():
    """outer_surface triangulates non-triangular PolyData instead of raising ValueError."""
    pv = pytest.importorskip("pyvista")
    from esp_analyzer.surface import outer_surface

    outer_box = pv.Cube(x_length=4.0, y_length=4.0, z_length=4.0)
    inner_box = pv.Cube(x_length=0.2, y_length=0.2, z_length=0.2)
    combined = outer_box.merge(inner_box)
    assert not combined.is_all_triangles

    cleaned = outer_surface(combined, coords=[[0.0, 0.0, 0.0]])
    assert cleaned.is_all_triangles
    assert cleaned.n_points == outer_box.n_points
    # All points of inner core cube were removed
    assert np.linalg.norm(cleaned.points, axis=1).min() > 1.0


def test_numerical_regression_points_and_full_surface():
    """Pinned point-wise ESP and full-3D-surface regression values across four molecules."""
    from esp_analyzer.surface import (
        BOHR_TO_ANGSTROM,
        build_density_surface,
        compute_surface_statistics,
        outer_surface,
    )

    cases = [
        (
            "h2o_631gd.wfn",
            [[0.0, 0.0, 2.5], [2.0, 0.0, 0.0]],
            [-0.0968365399, -0.0507409459],
        ),
        (
            "benzene.wfn",
            [[0.0, 0.0, 2.5], [4.0, 0.0, 0.0]],
            [-0.0229244472, 0.8682882573],
        ),
        (
            "cubane.wfn",
            [[0.0, 0.0, 3.5], [2.5, 2.5, 2.5]],
            [0.0384974418, 2.2654705084],
        ),
        (
            "gaussian_hi_lanl2dz.wfx",
            [[0.0, 0.0, 4.0], [3.0, 0.0, 0.0]],
            [5.3697916736, 0.0282672064],
        ),
    ]
    for fname, pts, exp_v in cases:
        wfn = read_wfn(os.path.join(SAMPLES, fname))
        vals = ElectrostaticPotential(wfn).evaluate(np.asarray(pts, dtype=float))
        assert np.allclose(vals, exp_v, rtol=1e-7, atol=1e-9), fname

    # Full 3D density-isosurface ESP regression on H2O, benzene, and ECP+EDF HI
    surf_cases = [
        ("h2o_631gd.wfn", 0.35, 42.257249, -0.06676592, 0.07914696, 0.00081234),
        ("benzene.wfn", 0.40, 124.502063, -0.03281803, 0.02326128, -0.00046908),
        (
            "gaussian_hi_lanl2dz.wfx",
            0.40,
            76.286321,
            -0.01364319,
            0.03473585,
            0.00381356,
        ),
    ]
    for fname, sp, exp_area, exp_vmin, exp_vmax, exp_vmean in surf_cases:
        wfn = read_wfn(os.path.join(SAMPLES, fname))
        mesh = outer_surface(
            build_density_surface(wfn, isovalue=0.001, spacing=sp),
            wfn.coords * BOHR_TO_ANGSTROM,
        )
        vals = ElectrostaticPotential(wfn).evaluate(mesh.points / BOHR_TO_ANGSTROM)
        st = compute_surface_statistics(mesh, vals)
        assert st["area_ang2"] == pytest.approx(exp_area, rel=1e-4), fname
        assert st["v_min_au"] == pytest.approx(exp_vmin, abs=1e-5), fname
        assert st["v_max_au"] == pytest.approx(exp_vmax, abs=1e-5), fname
        assert st["v_mean_au"] == pytest.approx(exp_vmean, abs=1e-5), fname


def test_atomic_number_empty_symbol_and_bsse_ghost_atoms(tmp_path):
    """Empty symbols fall back to charge; zero-charge BSSE ghosts always map to Z=0."""
    from esp_analyzer.cube import _atomic_number, export_gaussian_cube

    assert _atomic_number("", 6.5) == 6
    assert _atomic_number("", 8.0) == 8
    assert _atomic_number("", 0.0) == 0
    assert _atomic_number("", -1.0) == 0
    assert _atomic_number("C", 0.0) == 0  # BSSE element-labeled ghost atom
    assert _atomic_number("D", 0.0) == 0
    assert _atomic_number("D", 1.0) == 1
    assert _atomic_number("T", 1.0) == 1
    assert _atomic_number("I", 7.0) == 53  # ECP effective charge still resolves I
    assert _atomic_number("O", float("nan")) == 0
    assert _atomic_number("O") == 8
    assert _atomic_number("") == 0

    wfn = Wavefunction(
        symbols=["", "C"],
        coords=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
        charges=[6.5, 0.0],
        centers=[0, 1],
        types=[1, 1],
        exponents=[0.5, 0.4],
        coefficients=[[0.7, 0.2]],
        occ=[2.0],
    )
    out = tmp_path / "empty_and_ghost.cube"
    assert export_gaussian_cube(str(out), wfn, spacing=1.0, padding=1.0, kind="esp")
    lines = out.read_text(encoding="utf-8").splitlines()
    # First atom: empty symbol, charge 6.5 -> Z = 6
    assert int(lines[6].split()[0]) == 6
    assert float(lines[6].split()[1]) == pytest.approx(6.5)
    # Second atom: BSSE ghost labeled "C" with charge 0.0 -> Z = 0
    assert int(lines[7].split()[0]) == 0
    assert float(lines[7].split()[1]) == pytest.approx(0.0)


def test_ecp_core_cavity_removed_at_high_isovalues_and_multi_molecule_kept():
    """Coreless LANL2DZ HI strips enclosed I core cavities at >=0.065 a.u.; water dimer keeps both monomers."""
    pytest.importorskip("pyvista")
    from esp_analyzer.wavefunction import BOHR_TO_ANGSTROM

    hi = read_wfn(os.path.join(SAMPLES, "gaussian_hi_lanl2dz.wfx"))
    hi.core_centers = np.zeros(0, dtype=int)
    hi.core_exponents = np.zeros(0)
    hi.core_coefficients = np.zeros(0)
    iodine_ang = hi.coords[1] * BOHR_TO_ANGSTROM

    # At iso = 0.065 and 0.080 a.u., I core cavity reaches > 0.6 Angstrom but must be stripped.
    for iso, expected_n_points in ((0.065, 1562), (0.080, 1394)):
        surf = build_density_surface(hi, isovalue=iso, spacing=0.25, padding=5.0)
        assert surf is not None
        parts = surf.connectivity()
        n_regions = len(np.unique(parts.point_data["RegionId"]))
        assert n_regions == 1
        assert surf.n_points == expected_n_points
        min_dist_i = float(np.linalg.norm(surf.points - iodine_ang, axis=1).min())
        assert min_dist_i > 0.85

    # Verify cleaned iso = 0.080 ESP statistics match the true outer surface (not contaminated by core)
    surf80 = build_density_surface(hi, isovalue=0.080, spacing=0.25, padding=5.0)
    vals80 = ElectrostaticPotential(hi).evaluate(surf80.points / BOHR_TO_ANGSTROM)
    stats80 = compute_surface_statistics(surf80, vals80)
    assert stats80["area_ang2"] == pytest.approx(15.821665, rel=1e-4)
    assert stats80["v_max_au"] == pytest.approx(0.911646, rel=1e-4)
    assert stats80["sigma_tot_sq_au2"] == pytest.approx(0.0154326, rel=1e-3)

    # At iso = 0.100 a.u., H and I valence shells pinch apart (neither is an enclosed core cavity).
    surf100 = build_density_surface(hi, isovalue=0.100, spacing=0.25, padding=5.0)
    assert surf100 is not None
    parts100 = surf100.connectivity()
    assert len(np.unique(parts100.point_data["RegionId"])) == 2

    # Multi-molecule complex (water dimer) keeps ALL outer molecular surfaces.
    dimer = read_wfn(os.path.join(SAMPLES, "water_dimer.wfn"))
    for iso in (0.065, 0.100):
        surf_d = build_density_surface(dimer, isovalue=iso, spacing=0.25, padding=5.0)
        assert surf_d is not None
        parts_d = surf_d.connectivity()
        assert len(np.unique(parts_d.point_data["RegionId"])) == 2

    # All-electron cage (cubane) has no missing cores, so its internal cage void is not misstripped.
    cubane = read_wfn(os.path.join(SAMPLES, "cubane.wfn"))
    surf_c = build_density_surface(cubane, isovalue=0.065, spacing=0.25, padding=5.0)
    assert surf_c is not None
    assert len(np.unique(surf_c.connectivity().point_data["RegionId"])) == 2


def test_small_negative_natural_occupations_accepted(tmp_path):
    """A relaxed MP2 density has natural occupations just below zero; use them as is."""
    from esp_analyzer.cube import export_gaussian_cube

    wfn = _mp2_water()
    validate_wavefunction(wfn)
    assert wfn.occupations.min() == pytest.approx(-0.0004511, abs=1e-7)
    potential = ElectrostaticPotential(wfn)
    # Neutral only if the negative occupations are not clipped.
    far = wfn.coords.mean(axis=0) + 400.0 * np.vstack([np.eye(3), -np.eye(3)])
    assert abs(potential.evaluate(far).mean() * 400.0) < 1e-6
    assert build_density_surface(wfn, spacing=0.5).n_open_edges == 0
    for kind in ("esp", "density"):
        out = tmp_path / f"{kind}.cube"
        assert export_gaussian_cube(str(out), wfn, spacing=1.5, kind=kind)


def test_occupations_of_a_spin_contaminated_density_are_accepted_with_a_note():
    """UMP2 of the pyridine cation reaches -0.25 with a whole number of electrons."""
    wfn = _mp2_water()
    assert missing_electrons_note(wfn) == ""
    wfn.occupations[[0, -1]] += (0.25, -0.25)
    validate_wavefunction(wfn)
    ElectrostaticPotential(wfn)
    assert "occupation of -0.25" in missing_electrons_note(wfn)

    wfn.occupations[-1] = -0.51
    with pytest.raises(WfnError, match="must not be negative"):
        validate_wavefunction(wfn)


def _mp2_water():
    return read_wfn(os.path.join(SAMPLES, "gaussian_h2o_mp2.wfn"))


def test_surface_that_leaves_the_grid_is_refused():
    """A clipped surface has a wrong area and wrong statistics."""
    wfn = read_wfn(os.path.join(SAMPLES, "h2o_631gd.wfn"))
    with pytest.raises(ValueError, match="Increase the padding"):
        build_density_surface(wfn, isovalue=0.001, spacing=0.25, padding=3.0)
    assert build_density_surface(wfn, spacing=0.25, padding=4.0).n_open_edges == 0


@pytest.mark.parametrize(
    ("isovalue", "spacing", "padding"),
    [(0.0001, 0.25, 6.0), (0.0002, 0.25, 6.0), (0.001, 0.6, 6.0)],
)
def test_unresolved_ecp_core_hole_leaves_no_surface(isovalue, spacing, padding):
    """An ECP core hole of about one voxel must not add a piece at the nucleus."""
    wfn = read_wfn(os.path.join(SAMPLES, "gaussian_hi_lanl2dz.wfx"))
    wfn.core_centers = np.zeros(0, dtype=int)
    wfn.core_exponents = np.zeros(0)
    wfn.core_coefficients = np.zeros(0)
    assert wfn.missing_cores() == [1]
    surface = build_density_surface(wfn, isovalue, spacing, padding)
    nearest = np.linalg.norm(
        surface.points / BOHR_TO_ANGSTROM - wfn.coords[1], axis=1
    ).min()
    assert nearest > 3.0


def test_grid_size_limit_refused_before_allocation(tmp_path, monkeypatch):
    """A grid of too many points is refused with a message instead of filling the memory."""
    pytest.importorskip("pyvista")
    from esp_analyzer import surface
    from esp_analyzer.cube import export_gaussian_cube

    benzene = read_wfn(os.path.join(SAMPLES, "benzene.wfn"))
    low, high = benzene.coords.min(axis=0) - 12.0, benzene.coords.max(axis=0) + 12.0
    with pytest.raises(ValueError, match="increase the spacing"):
        surface.grid_shape(low, high, 0.08)  # 50 million points

    monkeypatch.setattr(surface, "MAX_GRID_POINTS", 1000)
    wfn = read_wfn(os.path.join(SAMPLES, "h2o_631gd.wfn"))
    with pytest.raises(ValueError, match="increase the spacing"):
        build_density_surface(wfn, spacing=1.0)
    for kind in ("esp", "density"):
        path = tmp_path / f"{kind}.cube"
        with pytest.raises(ValueError, match="increase the spacing"):
            export_gaussian_cube(str(path), wfn, spacing=1.0, kind=kind)
        assert not path.exists()


def test_tasks_are_made_on_demand(monkeypatch):
    """The first Cancel check comes after one batch, not after listing all tasks."""
    potential = ElectrostaticPotential(read_wfn(os.path.join(SAMPLES, "h2o_631gd.wfn")))
    made = [0]
    original = potential._tasks

    def counted(count):
        for task in original(count):
            made[0] += 1
            yield task

    monkeypatch.setattr(potential, "_tasks", counted)
    points = np.random.default_rng(0).uniform(3.0, 6.0, (60_000, 3))
    fractions = []
    assert potential.evaluate(points, lambda f: fractions.append(f) or False) is None
    assert 0.0 < fractions[0] < 1.0
    assert made[0] == 8

    made[0] = 0
    fractions.clear()
    assert potential.evaluate(points[:4500], fractions.append) is not None
    assert fractions[-1] == 1.0


def test_cancelled_cube_export_keeps_the_old_file(tmp_path):
    """Stopping while the file is written leaves neither a partial nor a lost file."""
    from esp_analyzer.cube import write_gaussian_cube

    wfn = read_wfn(os.path.join(SAMPLES, "h2o_631gd.wfn"))
    path = tmp_path / "out.cube"
    path.write_text("old", encoding="utf-8")
    calls = iter([False, True])
    with pytest.raises(InterruptedError):
        write_gaussian_cube(
            str(path),
            wfn,
            np.zeros((4, 4, 4)),
            [0, 0, 0],
            1.0,
            stop=lambda: next(calls),
        )
    assert [p.name for p in tmp_path.iterdir()] == ["out.cube"]
    assert path.read_text(encoding="utf-8") == "old"


def test_vertices_lie_on_the_isosurface():
    """Linear interpolation left the vertices up to 6 % below the isovalue."""
    pytest.importorskip("pyvista")
    from esp_analyzer.wavefunction import BOHR_TO_ANGSTROM

    for name in ("h2o_631gd.wfn", "gaussian_hi_lanl2dz.wfx"):
        wfn = read_wfn(os.path.join(SAMPLES, name))
        mesh = build_density_surface(wfn, isovalue=0.001, spacing=0.3)
        rho = wfn.density(np.asarray(mesh.points, dtype=float) / BOHR_TO_ANGSTROM)
        assert np.allclose(rho, 0.001, rtol=1e-4), name


def test_one_minimum_at_the_oxygen_of_water():
    """Vertices off the isosurface split the flat minimum at default settings."""
    pytest.importorskip("pyvista")
    from esp_analyzer.surface import find_surface_extrema
    from esp_analyzer.wavefunction import BOHR_TO_ANGSTROM

    for name, spacing in (("gaussian_h2o_mp2.wfn", 0.25), ("h2o_631gd.wfn", 0.30)):
        wfn = read_wfn(os.path.join(SAMPLES, name))
        mesh = build_density_surface(wfn, isovalue=0.001, spacing=spacing)
        points = np.asarray(mesh.points, dtype=float) / BOHR_TO_ANGSTROM
        values = ElectrostaticPotential(wfn).evaluate(points)
        found = find_surface_extrema(mesh, values, wfn=wfn)
        assert [e["kind"] for e in found].count("Min") == 1, name


@pytest.mark.parametrize(
    "name, area, v_min, v_max, pi",
    [
        ("h2o_631gd.wfn", 42.3128, -0.066780, 0.079217, 0.041441),
        ("water_dimer.wfn", 78.0737, -0.074198, 0.088864, 0.037152),
        ("gaussian_hi_lanl2dz.wfx", 76.3739, -0.013669, 0.034725, 0.013855),
    ],
)
def test_surface_agrees_with_multiwfn(name, area, v_min, v_max, pi):
    """Printed by Multiwfn 3.8(dev), main function 12, rho = 0.001, spacing 0.25 Bohr."""
    pytest.importorskip("pyvista")
    from esp_analyzer.wavefunction import BOHR_TO_ANGSTROM

    wfn = read_wfn(os.path.join(SAMPLES, name))
    mesh = build_density_surface(wfn, isovalue=0.001, spacing=0.25)
    points = np.asarray(mesh.points, dtype=float) / BOHR_TO_ANGSTROM
    stats = compute_surface_statistics(
        mesh, ElectrostaticPotential(wfn).evaluate(points)
    )
    assert stats["area_ang2"] == pytest.approx(area, rel=5e-4)
    assert stats["v_min_au"] == pytest.approx(v_min, abs=6e-5)
    assert stats["v_max_au"] == pytest.approx(v_max, abs=6e-5)
    assert stats["pi_au"] == pytest.approx(pi, rel=1e-3)


@pytest.mark.parametrize(
    "isovalue, padding, area, v_min, v_max, pi",
    [
        (0.0004, 8.0, 91.269, -0.063154, 0.068792, 0.030824),
        (0.002, 6.0, 68.225, -0.084182, 0.11356, 0.043465),
        (0.01, 6.0, 46.266, -0.10834, 0.23381, 0.068476),
    ],
)
def test_other_isovalues_agree_with_multiwfn(isovalue, padding, area, v_min, v_max, pi):
    """The water dimer; printed by Multiwfn as above."""
    pytest.importorskip("pyvista")
    from esp_analyzer.wavefunction import BOHR_TO_ANGSTROM

    wfn = read_wfn(os.path.join(SAMPLES, "water_dimer.wfn"))
    mesh = build_density_surface(wfn, isovalue=isovalue, spacing=0.25, padding=padding)
    points = np.asarray(mesh.points, dtype=float) / BOHR_TO_ANGSTROM
    stats = compute_surface_statistics(
        mesh, ElectrostaticPotential(wfn).evaluate(points)
    )
    assert stats["area_ang2"] == pytest.approx(area, rel=5e-4)
    # The extremes are those of the vertices, so they depend on the mesh.
    assert stats["v_min_au"] == pytest.approx(v_min, rel=2e-3)
    assert stats["v_max_au"] == pytest.approx(v_max, rel=2e-3)
    assert stats["pi_au"] == pytest.approx(pi, rel=1e-3)


def test_caffeine_agrees_with_multiwfn():
    """V at vertices of the rho = 0.001 surface of Multiwfn: extremes and four others."""
    points, printed = zip(
        ([-9.1521613, 0.2068043, -0.0486128], -0.06006908),
        ([8.7641851, 1.8408149, 0.1656975], 0.05026779),
        ([-4.0733591, 3.9813028, -3.0181692], 0.00875511),
        ([6.6401125, -5.4128949, -2.3292008], 0.02171862),
        ([-7.2294326, 6.2167423, -0.3254879], 0.01061522),
        ([-4.5038918, -5.9272619, 3.3337851], 0.00352588),
    )
    with gzip.open(os.path.join(SAMPLES, "caffeine.wfn.gz"), "rt") as handle:
        wfn = parse_wfn(handle.read())
    np.testing.assert_allclose(wfn.density(np.array(points)), 0.001, rtol=0.05)
    values = ElectrostaticPotential(wfn).evaluate(np.array(points))
    np.testing.assert_allclose(values, printed, atol=1e-6)


def test_missing_electrons_are_reported():
    """A file without all occupied orbitals gives the molecule a false charge."""
    from esp_analyzer.esp import missing_electrons_note

    for name in sorted(os.listdir(SAMPLES)):
        if name.endswith((".wfn", ".wfx")):
            assert missing_electrons_note(read_wfn(os.path.join(SAMPLES, name))) == ""

    wfn = read_wfn(os.path.join(SAMPLES, "h2o_631gd.wfn"))
    wfn.occupations[-1] = 1.46997
    assert "9.47 electrons, not a whole number" in missing_electrons_note(wfn)
    wfn.occupations[-1] = 0.0
    assert missing_electrons_note(wfn) == ""  # a .wfn file states no number
    wfn.alpha_electrons = wfn.beta_electrons = 5.0
    assert "8.00 electrons, but the file states 10" in missing_electrons_note(wfn)
    far = ElectrostaticPotential(wfn).evaluate([[500.0, 0.0, 0.0]])[0]
    assert far * 500.0 == pytest.approx(2.0, abs=0.01)


def test_cancel_while_the_vertices_are_moved():
    from esp_analyzer.surface import _onto_isosurface

    wfn = read_wfn(os.path.join(SAMPLES, "h2o_631gd.wfn"))
    points = np.random.default_rng(1).uniform(3.0, 4.0, (200_000, 3))
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 1

    with pytest.raises(InterruptedError):
        _onto_isosurface(points, wfn, 0.001, 0.25, stop)
    assert len(calls) == 2
