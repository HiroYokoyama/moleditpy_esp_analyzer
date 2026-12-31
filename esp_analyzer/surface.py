"""Electron-density isosurface extraction, ESP surface statistics, and extrema."""

from __future__ import annotations

import math

import numpy as np

from .results import Results
from .wavefunction import BOHR_TO_ANGSTROM, WfnError, evaluate_blocks

#: Conversion factor from Hartree/e (a.u.) to kcal/mol.
HARTREE_TO_KCAL = 627.5094740631

#: Largest radius (Bohr) searched for the density hole of a missing ECP core.
_HOLE_REACH = 4.0

#: Upper bound on grid points, rejected before any allocation. The grid itself keeps
#: one float64 per point; the coordinates are made in blocks.
MAX_GRID_POINTS = 32_000_000


def grid_shape(low, high, spacing):
    """Points along x, y and z from *low* to at least *high*, or a ValueError."""
    counts = np.maximum(2.0, np.ceil((high - low) / spacing) + 1.0)
    if counts.prod() > MAX_GRID_POINTS:
        raise ValueError(
            f"The grid would have {counts.prod():,.0f} points; increase the spacing "
            f"or reduce the padding (limit {MAX_GRID_POINTS:,})."
        )
    return tuple(int(n) for n in counts)


def grid_positions(low, spacing, shape, index, order="C"):
    """Coordinates of the grid points with the flat indices *index*."""
    return low + spacing * np.stack(np.unravel_index(index, shape, order), axis=1)


def density_grid(wfn, low, spacing, shape, progress=None, stop=None):
    """Density on a grid from *low* in steps of *spacing* (Bohr), as a 3D array.

    None if *progress(fraction)* returned False; InterruptedError if *stop()* is True.
    """
    axes = [start + spacing * np.arange(n) for start, n in zip(low, shape)]
    rho = np.empty(shape)
    halted = []

    def job(block):
        part = [axis[which] for axis, which in zip(axes, block)]
        rho[block] = wfn.block_density(*part).reshape([len(axis) for axis in part])

    def report(fraction):
        if progress is not None and progress(fraction) is False:
            halted.append(True)

    def cancelled():
        return bool(halted) or (stop is not None and stop())

    finished = evaluate_blocks(shape, job, report, cancelled)
    if stop is not None and stop():
        raise InterruptedError("stopped by the user")
    return rho if finished and not halted else None


def _outward_gradient_flux(points, faces, wfn):
    """Flux of grad(rho) outward across a closed triangulated component.

    Positive for a hollow low-density cavity (rho < iso inside, rho > iso
    outside) and negative for an outer molecular surface (rho > iso inside).
    Independent of triangle winding because signed volume orients the normals.
    """
    v0 = points[faces[:, 0]]
    v1 = points[faces[:, 1]]
    v2 = points[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    centroids = (v0 + v1 + v2) / 3.0
    origin = centroids.mean(axis=0)
    signed_vol = float(np.einsum("ij,ij->i", centroids - origin, normals).sum())
    if signed_vol == 0.0:
        return None
    if signed_vol < 0.0:
        normals = -normals
    _, grad = wfn.gradient(centroids / BOHR_TO_ANGSTROM)
    return float(np.einsum("ij,ij->i", grad, normals).sum())


def _is_core_hole(piece, center, wfn, isovalue):
    """Whether *piece* (Angstrom) bounds the density hole of the ECP core at *center*.

    The density then stays below *isovalue* all the way from the nucleus. The inner wall
    of a cage round an ion lies beyond the electron shell of the ion, or far away.
    """
    apart = np.linalg.norm(piece - center, axis=1) / BOHR_TO_ANGSTROM
    if apart.max() > _HOLE_REACH:
        return False
    if isovalue is None:
        return True
    some = piece[:: max(1, len(piece) // 50)]
    share = np.linspace(0.0, 0.8, 17)[
        :, None, None
    ]  # vertices are not on the hole's edge
    rays = (center + share * (some - center)).reshape(-1, 3) / BOHR_TO_ANGSTROM
    return bool((wfn.density(rays) < isovalue).all())


def outside_cores(points, region, coords, *, wfn=None, isovalue=None, faces=None):
    """Mask of *points* excluding enclosed cavities inside an ECP atom core.

    *points* and *coords* are in Angstrom; *region* labels connected pieces.
    When *wfn* is provided, only enclosed components that surround a
    ``wfn.missing_cores()`` nucleus (with ``rho < isovalue`` when given) and
    exhibit an outward density gradient (low-density interior) are removed, and only if
    nothing but the hole of that core lies between the nucleus and the component.
    Without *wfn*, any component strictly enclosed by another component's
    bounding box and containing a nuclear coordinate is treated as a core shell.
    """
    labels = np.unique(region)
    if len(labels) <= 1:
        return np.ones(len(points), dtype=bool)
    centers = np.asarray(coords, dtype=float).reshape(-1, 3)
    if len(centers) == 0:
        return np.ones(len(points), dtype=bool)

    if wfn is not None:
        coreless = wfn.missing_cores()
        if not coreless:
            return np.ones(len(points), dtype=bool)
        if isovalue is not None:
            rho_nuclei = wfn.density(wfn.coords)
            coreless = [idx for idx in coreless if rho_nuclei[idx] < isovalue]
            if not coreless:
                return np.ones(len(points), dtype=bool)
        target_centers = centers[coreless]
    else:
        target_centers = centers

    pieces = [points[region == label] for label in labels]
    low = np.array([p.min(axis=0) for p in pieces])
    high = np.array([p.max(axis=0) for p in pieces])
    keep = np.ones(len(points), dtype=bool)
    face_arr = (
        np.asarray(faces, dtype=int).reshape(-1, 3) if faces is not None else None
    )

    for k, piece in enumerate(pieces):
        enclosed = ((low < low[k]) & (high > high[k])).all(axis=1).any()
        if not enclosed:
            continue
        inside_mask = ((target_centers >= low[k]) & (target_centers <= high[k])).all(
            axis=1
        )
        if not inside_mask.any():
            continue
        if wfn is not None:
            if not any(
                _is_core_hole(piece, center, wfn, isovalue)
                for center in target_centers[inside_mask]
            ):
                continue
            label = labels[k]
            flux = None
            if face_arr is not None:
                piece_faces = face_arr[(region[face_arr] == label).all(axis=1)]
                if len(piece_faces) > 0:
                    flux = _outward_gradient_flux(points, piece_faces, wfn)
            if flux is None:
                ref = target_centers[inside_mask].mean(axis=0)
                _, grad = wfn.gradient(piece / BOHR_TO_ANGSTROM)
                flux = float(np.einsum("ij,ij->i", grad, piece - ref).mean())
            if flux <= 0.0:
                continue
        keep[region == labels[k]] = False
    return keep


def outer_surface(surface, coords, *, wfn=None, isovalue=None):
    """The triangles of *surface* that are not enclosed inside an atom core."""
    import pyvista as pv

    if surface.n_cells > 0 and not surface.is_all_triangles:
        surface = surface.triangulate()
    parts = surface.connectivity()
    points = np.asarray(parts.points, dtype=float)
    triangles = np.asarray(parts.faces).reshape(-1, 4)[:, 1:]
    keep = outside_cores(
        points,
        np.asarray(parts.point_data["RegionId"]),
        coords,
        wfn=wfn,
        isovalue=isovalue,
        faces=triangles,
    )
    if keep.all():
        return surface
    triangles = (np.cumsum(keep) - 1)[triangles[keep[triangles].all(axis=1)]]
    if len(triangles) == 0:
        return pv.PolyData()
    sizes = np.full((len(triangles), 1), 3)
    return pv.PolyData(points[keep], np.hstack([sizes, triangles]))


def _core_hole_radius(wfn, center, isovalue):
    """Radius (Bohr) of the density hole that an ECP leaves around *center*.

    None if the density at the nucleus reaches *isovalue*; infinite if the hole is open:
    the file then holds no electrons that would put the surface around this atom.
    """
    axis = np.array([-1.0, 0.0, 1.0])
    directions = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
    directions = directions[np.abs(directions).sum(axis=1) > 0]
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    radii = np.arange(0.0, _HOLE_REACH, 0.02)
    rays = center + radii[:, None, None] * directions
    above = wfn.density(rays.reshape(-1, 3)).reshape(len(radii), -1) >= isovalue
    if above[0].any():
        return None
    if not above.any(axis=0).all():
        return math.inf
    return float(radii[above.argmax(axis=0)].max())


def _fill_core_holes(rho, low, spacing, shape, wfn, isovalue):
    """Raise the density inside the holes of missing ECP cores to *isovalue*.

    A hole of about one voxel yields a tiny closed piece that cannot be told from a
    real surface afterwards, so it must not reach the contour filter. *rho* is in
    Fortran order. Returns the indices of the atoms whose hole is open: the surface does
    not enclose them.
    """
    bare = []
    for index in wfn.missing_cores():
        center = wfn.coords[index]
        radius = _core_hole_radius(wfn, center, isovalue)
        if radius is None:
            continue
        if math.isinf(radius):
            bare.append(index)
            continue
        reach = 1.5 * radius
        first = np.floor((center - reach - low) / spacing).astype(int)
        last = np.ceil((center + reach - low) / spacing).astype(int) + 1
        box = [np.arange(max(0, i), min(n, j)) for i, j, n in zip(first, last, shape)]
        near = np.ravel_multi_index(np.meshgrid(*box, indexing="ij"), shape, order="F")
        near = near.ravel()
        points = grid_positions(low, spacing, shape, near, order="F")
        apart = np.linalg.norm(points - center, axis=1)
        inside = (apart <= reach) & (rho[near] < isovalue)
        near, points = near[inside], points[inside]
        # Inside the hole, the density stays low all the way from the nucleus.
        share = np.linspace(0.0, 1.0, 41)[:, None, None]
        rays = center + share * (points - center)
        along = wfn.density(rays.reshape(-1, 3)).reshape(len(share), -1)
        rho[near[(along < isovalue).all(axis=0)]] = 2.0 * isovalue
    return bare


def _reaches_edge(rho, dims, isovalue):
    """Whether the region above *isovalue* touches a face of the grid."""
    above = rho.reshape(tuple(dims)[::-1]) >= isovalue
    return any(
        above.take(side, axis=axis).any() for axis in range(3) for side in (0, -1)
    )


def _onto_isosurface(points, wfn, isovalue, spacing, stop=None):
    """Move the vertices of the contour (Bohr) onto the isosurface.

    The contour filter interpolates linearly between grid points, but the density decays
    exponentially: at a spacing of 0.25 Bohr the vertices lie up to 6 % below the
    isovalue, unevenly, which shifts the ESP and splits its flat extrema. Two Newton
    steps on ln(rho) along the gradient remove that. A vertex that would leave its voxel
    is not moved. Raises InterruptedError as soon as *stop* returns True.
    """
    size = max(1000, 1_500_000 // max(1, len(wfn.exponents)))
    if len(points) > size:  # in blocks, so that Cancel is obeyed
        blocks = [points[i : i + size] for i in range(0, len(points), size)]
        return np.concatenate(
            [_onto_isosurface(b, wfn, isovalue, spacing, stop) for b in blocks]
        )
    if stop is not None and stop():
        raise InterruptedError("stopped by the user")
    moved = points.copy()
    for _ in range(2):
        rho, gradient = wfn.gradient(moved)
        slope = np.einsum("ij,ij->i", gradient, gradient)
        good = (rho > 0.0) & (slope > 0.0)
        step = np.zeros_like(rho)
        step[good] = np.log(isovalue / rho[good]) * rho[good] / slope[good]
        moved += step[:, None] * gradient
    far = ~(np.linalg.norm(moved - points, axis=1) <= spacing)
    moved[far] = points[far]
    return moved


def build_density_surface(
    wfn, isovalue=0.001, spacing=0.25, padding=6.0, progress=None, stop=None
):
    """Build the electron-density isosurface (in Angstrom) from *wfn*.

    *isovalue* is in a.u. (e/Bohr^3); *spacing* and *padding* are in Bohr.
    Returns a PyVista PolyData mesh in Angstrom, or None if the isosurface is
    empty or cancelled. Its field data "bare_atoms" lists the ECP atoms that keep too few
    electrons in the file to lie inside the surface. Raises ValueError if the isosurface does not fit in the grid,
    because the statistics of an open surface are meaningless.
    """
    import pyvista as pv

    isovalue = float(isovalue)
    spacing = float(spacing)
    padding = float(padding)
    if not math.isfinite(isovalue) or isovalue <= 0:
        raise ValueError("Isovalue must be positive and finite.")
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("Grid spacing must be positive and finite.")
    if not math.isfinite(padding) or padding < 0:
        raise ValueError("Padding must be non-negative and finite.")
    if len(wfn.coords) == 0:
        return None

    low = wfn.coords.min(axis=0) - padding
    high = wfn.coords.max(axis=0) + padding
    dims = grid_shape(low, high, spacing)

    grid = pv.ImageData(
        dimensions=dims,
        spacing=(spacing * BOHR_TO_ANGSTROM,) * 3,
        origin=tuple(float(v) for v in (low * BOHR_TO_ANGSTROM)),
    )
    density = density_grid(wfn, low, spacing, dims, progress, stop)
    if density is None:
        return None
    rho = density.ravel(order="F")

    if _reaches_edge(rho, dims, isovalue):
        raise ValueError(
            f"The rho = {isovalue:g} a.u. isosurface does not fit in the grid with a "
            f"padding of {padding:g} Bohr. Increase the padding."
        )
    bare = _fill_core_holes(rho, low, spacing, dims, wfn, isovalue)
    grid.point_data["rho"] = rho
    surface = grid.contour([float(isovalue)], scalars="rho")
    if surface.n_points == 0:
        return None
    surface = outer_surface(
        surface,
        wfn.coords * BOHR_TO_ANGSTROM,
        wfn=wfn,
        isovalue=isovalue,
    )
    if surface.n_points == 0:
        return None
    if stop is not None and stop():
        raise InterruptedError("stopped by the user")
    vertices = np.asarray(surface.points, dtype=float) / BOHR_TO_ANGSTROM
    surface.points = (
        _onto_isosurface(vertices, wfn, isovalue, spacing, stop) * BOHR_TO_ANGSTROM
    )
    if bare:
        surface.field_data["bare_atoms"] = np.array(bare)
    return surface


def compute_surface_statistics(surface, values_au):
    """Area-weighted Politzer-Murray descriptors of ESP on *surface* (Angstrom).

    *values_au* are the electrostatic potential values at the mesh vertices
    (in Hartree/e). Returns a dict with areas (Angstrom^2), extrema (a.u. and
    kcal/mol), averages, variances, balance parameter nu, and internal charge
    separation Pi.
    """
    if surface.n_cells > 0 and not surface.is_all_triangles:
        surface = surface.triangulate()
    points = np.asarray(surface.points, dtype=float)
    values = np.asarray(values_au, dtype=float)
    if len(points) == 0 or len(values) != len(points):
        raise ValueError("Surface vertices and ESP values must be non-empty and match.")
    if not np.isfinite(values).all():
        raise ValueError("ESP values on the surface must be finite.")

    faces = np.asarray(surface.faces, dtype=int).reshape(-1, 4)[:, 1:]
    v0 = points[faces[:, 0]]
    v1 = points[faces[:, 1]]
    v2 = points[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    tri_v = (values[faces[:, 0]] + values[faces[:, 1]] + values[faces[:, 2]]) / 3.0

    total_area = float(areas.sum())
    pos_mask = tri_v >= 0.0
    neg_mask = ~pos_mask
    pos_area = float(areas[pos_mask].sum())
    neg_area = float(areas[neg_mask].sum())

    if total_area > 0.0:
        v_mean = float(np.dot(areas, tri_v) / total_area)
        pi_au = float(np.dot(areas, np.abs(tri_v - v_mean)) / total_area)
    else:
        v_mean = float(values.mean())
        pi_au = float(np.abs(values - v_mean).mean())

    if pos_area > 0.0:
        v_pos_mean = float(np.dot(areas[pos_mask], tri_v[pos_mask]) / pos_area)
        sigma_pos_sq = float(
            np.dot(areas[pos_mask], (tri_v[pos_mask] - v_pos_mean) ** 2) / pos_area
        )
    else:
        v_pos_mean = 0.0
        sigma_pos_sq = 0.0

    if neg_area > 0.0:
        v_neg_mean = float(np.dot(areas[neg_mask], tri_v[neg_mask]) / neg_area)
        sigma_neg_sq = float(
            np.dot(areas[neg_mask], (tri_v[neg_mask] - v_neg_mean) ** 2) / neg_area
        )
    else:
        v_neg_mean = 0.0
        sigma_neg_sq = 0.0

    sigma_tot_sq = sigma_pos_sq + sigma_neg_sq
    nu = (
        float((sigma_pos_sq * sigma_neg_sq) / (sigma_tot_sq**2))
        if sigma_tot_sq > 0.0
        else 0.0
    )

    min_idx = int(np.argmin(values))
    max_idx = int(np.argmax(values))

    return {
        "n_points": len(points),
        "n_triangles": len(faces),
        "area_ang2": total_area,
        "pos_area_ang2": pos_area,
        "neg_area_ang2": neg_area,
        "v_min_au": float(values[min_idx]),
        "v_max_au": float(values[max_idx]),
        "v_min_kcal": float(values[min_idx] * HARTREE_TO_KCAL),
        "v_max_kcal": float(values[max_idx] * HARTREE_TO_KCAL),
        "min_point_ang": tuple(float(x) for x in points[min_idx]),
        "max_point_ang": tuple(float(x) for x in points[max_idx]),
        "v_mean_au": v_mean,
        "v_pos_mean_au": v_pos_mean,
        "v_neg_mean_au": v_neg_mean,
        "sigma_pos_sq_au2": sigma_pos_sq,
        "sigma_neg_sq_au2": sigma_neg_sq,
        "sigma_tot_sq_au2": sigma_tot_sq,
        "nu": nu,
        "pi_au": pi_au,
    }


def find_surface_extrema(surface, values_au, wfn=None, merge_radius=0.8):
    """Find local maxima and minima of *values_au* on the triangulated *surface*.

    A vertex is kept only if it is maximal (or minimal) among all surface vertices
    within *merge_radius* Angstrom, suppressing marching-cubes discretization ripples
    on flat regions such as aromatic pi clouds. Extrema of the same kind within
    *merge_radius* Angstrom are merged, keeping the more extreme point.
    """
    if surface.n_cells > 0 and not surface.is_all_triangles:
        surface = surface.triangulate()
    points = np.asarray(surface.points, dtype=float)
    values = np.asarray(values_au, dtype=float)
    faces = np.asarray(surface.faces, dtype=int).reshape(-1, 4)[:, 1:]
    n = len(points)
    if n == 0 or len(faces) == 0:
        return []
    if len(values) != n:
        raise ValueError("Surface vertices and ESP values must have the same length.")
    merge_radius = float(merge_radius)
    if not math.isfinite(merge_radius) or merge_radius < 0:
        raise ValueError("Merge radius must be non-negative and finite.")
    if not np.isfinite(values).all() or not np.isfinite(points).all():
        raise ValueError("Surface vertices and ESP values must be finite.")

    neighbors = [set() for _ in range(n)]
    for a, b, c in faces:
        neighbors[a].update((b, c))
        neighbors[b].update((a, c))
        neighbors[c].update((a, b))

    # Pre-filter by 1-ring mesh neighbors, then verify over the full merge_radius
    # ball, looked up in a uniform grid so large surfaces stay near-linear.
    use_ball = merge_radius > 0.0
    r2 = float(merge_radius) ** 2
    cells = {}
    if use_ball:
        for idx, cell in enumerate(np.floor(points / merge_radius).astype(int)):
            cells.setdefault(tuple(cell), []).append(idx)

    def ball_values(i):
        cell = np.floor(points[i] / merge_radius).astype(int)
        near = [
            idx
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            for idx in cells.get((cell[0] + dx, cell[1] + dy, cell[2] + dz), ())
        ]
        near = np.asarray(near, dtype=int)
        return values[near[np.sum((points[near] - points[i]) ** 2, axis=1) <= r2]]

    raw_max, raw_min = [], []
    for i, nbrs in enumerate(neighbors):
        if not nbrs:
            continue
        nbr_vals = values[list(nbrs)]
        vi = values[i]
        if vi >= nbr_vals.max() and vi > nbr_vals.min():
            if not use_ball or vi >= ball_values(i).max():
                raw_max.append(i)
        elif (
            vi <= nbr_vals.min()
            and vi < nbr_vals.max()
            and (not use_ball or vi <= ball_values(i).min())
        ):
            raw_min.append(i)

    def _merge(indices, descending):
        ordered = sorted(indices, key=lambda idx: values[idx], reverse=descending)
        kept = []
        for idx in ordered:
            pt = points[idx]
            if all(
                np.linalg.norm(pt - points[other]) >= merge_radius for other in kept
            ):
                kept.append(idx)
        return kept

    kept_max = _merge(raw_max, descending=True)
    kept_min = _merge(raw_min, descending=False)

    coords_ang = wfn.coords * BOHR_TO_ANGSTROM if wfn is not None else None

    def _entry(kind, idx):
        pt = points[idx]
        val = float(values[idx])
        nearest = ""
        if coords_ang is not None and len(coords_ang) > 0:
            atom_idx = int(np.argmin(np.linalg.norm(coords_ang - pt, axis=1)))
            nearest = f"{wfn.symbols[atom_idx]}{atom_idx + 1}"
        return {
            "kind": kind,
            "value_au": val,
            "value_kcal": val * HARTREE_TO_KCAL,
            "x_ang": float(pt[0]),
            "y_ang": float(pt[1]),
            "z_ang": float(pt[2]),
            "nearest_atom": nearest,
        }

    return [_entry("Max", i) for i in kept_max] + [_entry("Min", i) for i in kept_min]


def to_results(wfn, result, data):
    """The Results that hold *result* and what JSON knows of the window, *data*."""
    data = {**data, "bare_atoms": [int(k) for k in result.get("bare_atoms", ())]}
    for key in ("isovalue", "spacing", "padding"):
        data[key] = float(result[key])
    surface = result["surface"]
    arrays = {
        "points": np.asarray(surface.points, dtype=float),
        "faces": np.asarray(surface.faces, dtype=int).reshape(-1, 4)[:, 1:],
        "values": np.asarray(result["values_au"], dtype=float),
    }
    return Results({"wfn": wfn}, arrays, data, result.get("version", ""))


def from_results(results):
    """The result of a result file as the window needs it; WfnError if damaged."""
    import pyvista as pv

    points = results.array("points", None, 3)
    faces = results.array("faces", None, 3).astype(int)
    values = results.array("values", len(points))
    if not len(points) or not len(faces) or faces.min() < 0:
        raise WfnError("The result file is damaged: faces.")
    if faces.max() >= len(points):
        raise WfnError("The result file is damaged: faces.")
    try:
        numbers = {
            key: float(results.data[key]) for key in ("isovalue", "spacing", "padding")
        }
        bare = [int(k) for k in results.data["bare_atoms"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise WfnError("The result file is damaged.") from exc
    if any(not 0 <= k < len(results.wfn.symbols) for k in bare):
        raise WfnError("The result file is damaged: atoms.")
    surface = pv.PolyData(points, np.insert(faces, 0, 3, axis=1).ravel())
    return {
        "surface": surface,
        "values_au": values,
        "stats": compute_surface_statistics(surface, values),
        "extrema": find_surface_extrema(surface, values, wfn=results.wfn),
        "bare_atoms": bare,
        "version": results.version,
        **numbers,
    }
