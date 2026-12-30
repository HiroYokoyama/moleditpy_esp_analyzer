"""Exact electrostatic potential from .wfn/.wfx primitive Cartesian Gaussians.

V(r) = sum_A Z_A / |r - R_A| - integral of rho(r') / |r - r'| dr'.

The electron density (both occupied orbitals and optional .wfx EDF core
densities) is expanded in Hermite Gaussians (McMurchie and Davidson,
J. Comput. Phys. 1978, 26, 218), whose Coulomb potential is evaluated
analytically via the Boys function F_m. Everything here is in atomic units.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import numpy as np

#: Products of primitives whose potential stays below this are left out (a.u.).
_THRESHOLD = 1e-11
#: Beyond this argument the Boys function equals its asymptotic form.
_LARGE_T = 40.0
_STEP = 0.1
_TAYLOR = 6
#: Hermite centres times points handled at once.
_BLOCK = 60_000
#: Relaxed MP2 and CI densities have natural occupations slightly below zero.
#: Spin-contaminated UMP2 densities reach about -0.25; far below, the file is wrong.
_LOWEST_OCCUPATION = -0.5
#: A lower occupation than this one gets a note; it is still used unchanged.
_UNUSUAL_OCCUPATION = -0.1
#: The occupations of a complete file add up to the number of electrons this closely.
_WHOLE_ELECTRONS = 0.05


def _boys_table(order):
    """F_m on a grid of step _STEP, for m up to *order* + _TAYLOR."""
    t = np.arange(0.0, _LARGE_T + 2 * _STEP, _STEP)
    top = order + _TAYLOR
    term = np.full_like(t, 1.0 / (2 * top + 1))
    total = term.copy()
    k = top
    while term.max() > 1e-17 * total.min():
        k += 1
        term = term * 2.0 * t / (2 * k + 1)
        total += term
    decay = np.exp(-t)
    table = np.empty((top + 1, len(t)))
    table[top] = total * decay
    for m in range(top, 0, -1):
        table[m - 1] = (2.0 * t * table[m] + decay) / (2 * m - 1)
    return table


def boys(order, t, table):
    """F_0 ... F_order at *t* (any shape), stacked on the first axis."""
    result = np.empty((order + 1,) + t.shape)
    small = t < _LARGE_T
    near = np.where(small, t, 0.0)
    index = np.rint(near / _STEP).astype(np.intp)
    delta = index * _STEP - near
    value = np.zeros_like(near)
    for k in range(_TAYLOR, -1, -1):
        value = value * delta / (k + 1) + table[order + k][index]
    decay = np.exp(-near)
    result[order] = value
    for m in range(order, 0, -1):
        result[m - 1] = (2.0 * near * result[m] + decay) / (2 * m - 1)
    if not small.all():
        far = t[~small]
        value = 0.5 * np.sqrt(np.pi / far)
        for m in range(order + 1):
            result[m][~small] = value
            value = value * (2 * m + 1) / (2.0 * far)
    return result


def _hermite(la, lb, a, b, distance):
    """E[i, j, t]: expansion of x_A^i x_B^j exp(-a x_A^2 - b x_B^2) in one dimension.

    The exponential prefactor of the product is included.
    """
    p = a + b
    pa, pb = -b / p * distance, a / p * distance
    e = np.zeros((la + 1, lb + 1, la + lb + 2))
    e[0, 0, 0] = math.exp(-a * b / p * distance * distance)
    steps = np.arange(1, la + lb + 2)

    def raised(row, shift):
        new = shift * row
        new[1:] += row[:-1] / (2.0 * p)
        new[:-1] += steps * row[1:]
        return new

    for i in range(la + 1):
        if i:
            e[i, 0] = raised(e[i - 1, 0], pa)
        for j in range(1, lb + 1):
            e[i, j] = raised(e[i, j - 1], pb)
    return e


def _indices(order):
    """(t, u, v) with t + u + v <= order, lower sums first."""
    return [
        (t, n - t - v, v)
        for n in range(order + 1)
        for v in range(n + 1)
        for t in range(n - v + 1)
    ]


def _occupation_note(wfn):
    """Say that the file holds an unusually negative occupation, or return ""."""
    lowest = float(wfn.occupations.min(initial=0.0))
    if lowest >= _UNUSUAL_OCCUPATION:
        return ""
    return (
        f"Warning: The file has a natural occupation of {lowest:.2f}. That is typical of a relaxed "
        "density of a spin-contaminated reference such as UHF, so the density "
        "may be poor."
    )


def missing_electrons_note(wfn):
    """Say why the density of the file is doubtful, or return "".

    Some programs write only a part of the natural orbitals of a correlated density.
    """
    total = wfn.electrons
    stated = round(total)
    said = "not a whole number"
    if wfn.alpha_electrons is not None and wfn.beta_electrons is not None:
        stated = wfn.alpha_electrons + wfn.beta_electrons
        said = f"but the file states {stated:g}"
    if abs(total - stated) <= _WHOLE_ELECTRONS:
        return _occupation_note(wfn)
    return (
        f"Warning: the orbitals hold {total:.2f} electrons, {said}. The file may lack "
        "occupied orbitals; the potential then contains a false charge."
    )


def validate_wavefunction(wfn):
    """Reject unphysical values the canonical reader passes through.

    wavefunction.py is shared verbatim across plugins and must not diverge,
    so the checks live here, on the loaded object. Primitive type numbers
    are not stored on the object (only their powers), so an out-of-range
    type surfaces as IndexError while reading; the GUI load path turns
    that into a clean message.
    """
    from .wavefunction import WfnError

    coords = np.asarray(wfn.coords, dtype=float)
    charges = np.asarray(wfn.charges, dtype=float)
    centers = np.asarray(wfn.centers)
    exponents = np.asarray(wfn.exponents, dtype=float)
    powers = np.asarray(wfn.powers)
    coefficients = np.asarray(wfn.coefficients, dtype=float)
    occupations = np.asarray(wfn.occupations, dtype=float)
    core_centers = np.asarray(wfn.core_centers)
    core_exponents = np.asarray(wfn.core_exponents, dtype=float)
    core_coefficients = np.asarray(wfn.core_coefficients, dtype=float)

    if coords.ndim != 2 or coords.shape[1:] != (3,) or len(coords) == 0:
        raise WfnError("The wavefunction has no atomic coordinates.")
    if charges.shape != (len(coords),):
        raise WfnError("The wavefunction nuclear charges do not match its atoms.")
    n_primitives = len(exponents)
    if (
        exponents.ndim != 1
        or centers.shape != (n_primitives,)
        or powers.shape != (n_primitives, 3)
    ):
        raise WfnError("The wavefunction primitive functions are inconsistent.")
    if (
        coefficients.ndim != 2
        or coefficients.shape[0] == 0
        or coefficients.shape[1] == 0
        or coefficients.shape[1] != n_primitives
        or occupations.shape != (coefficients.shape[0],)
    ):
        raise WfnError(
            "The wavefunction orbital coefficients and occupations are inconsistent."
        )
    if not (
        core_centers.ndim == core_exponents.ndim == core_coefficients.ndim == 1
        and len(core_centers) == len(core_exponents) == len(core_coefficients)
    ):
        raise WfnError("The wavefunction EDF core density is inconsistent.")

    for values in (
        coords,
        charges,
        exponents,
        coefficients,
        occupations,
        core_exponents,
        core_coefficients,
    ):
        if not np.isfinite(values).all():
            raise WfnError("The wavefunction holds values that are not numbers.")
    if len(exponents) and (exponents <= 0).any():
        raise WfnError("Primitive exponents must be positive.")
    if len(core_exponents) and (core_exponents <= 0).any():
        raise WfnError("EDF core exponents must be positive.")
    if (occupations < _LOWEST_OCCUPATION).any():
        raise WfnError("Orbital occupations must not be negative.")
    if len(centers) and (centers.min() < 0 or centers.max() >= len(coords)):
        raise WfnError("A function of the file belongs to no atom.")
    if len(core_centers) and (
        core_centers.min() < 0 or core_centers.max() >= len(coords)
    ):
        raise WfnError("An EDF core function of the file belongs to no atom.")
    if len(powers) and (powers < 0).any():
        raise WfnError("The file has functions beyond g, which are not supported.")


def _group_primitives(wfn):
    """Group primitives by (center, exponent, total angular momentum L)."""
    grouped = {}
    for idx, (center, exp, power) in enumerate(
        zip(wfn.centers, wfn.exponents, wfn.powers)
    ):
        total_l = int(power[0] + power[1] + power[2])
        key = (int(center), float(exp), total_l)
        grouped.setdefault(key, []).append((idx, tuple(int(v) for v in power)))

    shells = []
    for (center, exp, total_l), entries in grouped.items():
        indices = np.array([e[0] for e in entries], dtype=int)
        monomials = sorted({e[1] for e in entries})
        mono_map = {m: k for k, m in enumerate(monomials)}
        weights = np.zeros((len(entries), len(monomials)), dtype=float)
        for row, (_, mono) in enumerate(entries):
            weights[row, mono_map[mono]] = 1.0
        shells.append(
            (
                wfn.coords[center],
                exp,
                total_l,
                indices,
                monomials,
                weights,
            )
        )
    return shells


class ElectrostaticPotential:
    """Exact electrostatic potential V(r) of a Wavefunction at arbitrary points.

    Coordinates and returned values are in atomic units (Bohr and Hartree/e).
    *stop()* is polled during Hermite expansion; returning True raises
    InterruptedError.
    """

    def __init__(self, wfn, stop=None):
        validate_wavefunction(wfn)
        self.charges = self._nuclear_charges(wfn)
        self.nuclei = np.asarray(wfn.coords, dtype=float).reshape(-1, 3)
        density = (wfn.coefficients.T * wfn.occupations) @ wfn.coefficients
        self._groups = self._expand(wfn, density, stop)
        top = max(self._groups, default=0)
        self._table = _boys_table(top)

    @staticmethod
    def _nuclear_charges(wfn):
        """Nuclear charges consistent with including EDF core electrons.

        Gaussian .wfx files with ECP + EDF store the *effective* nuclear charge
        Z_eff in <Nuclear Charges> while placing the replaced core electrons in
        the EDF block. When the EDF core electrons are included in rho(r), add
        their integrated charge back to Z_eff so the total nuclear charge
        matches the full atomic number.
        """
        from .wavefunction import _ELEMENTS

        charges = np.asarray(wfn.charges, dtype=float).copy()
        if len(wfn.core_coefficients) == 0:
            return charges
        core_per_atom = np.zeros(len(charges), dtype=float)
        for center_idx, exp, coeff in zip(
            wfn.core_centers, wfn.core_exponents, wfn.core_coefficients
        ):
            if exp > 0.0:
                core_per_atom[int(center_idx)] += float(coeff) * (math.pi / exp) ** 1.5
        for idx, n_core in enumerate(core_per_atom):
            if n_core <= 0.0:
                continue
            sym = wfn.symbols[idx] if idx < len(wfn.symbols) else ""
            atomic_num = _ELEMENTS.index(sym) if sym in _ELEMENTS else 0
            if atomic_num > 0 and abs((charges[idx] + n_core) - atomic_num) < abs(
                charges[idx] - atomic_num
            ):
                charges[idx] += n_core
        return charges

    @staticmethod
    def _expand(wfn, density, stop=None):
        """{L: (exponents, centres, coefficients[centre, tuv])} of the density."""
        shells = _group_primitives(wfn)
        terms = {}
        for i, (centre_i, a, la, idx_i, mono_i, weight_i) in enumerate(shells):
            if stop is not None and stop():
                raise InterruptedError("stopped by the user")
            ma = np.array(mono_i)[:, None, :]
            for j in range(i + 1):
                centre_j, b, lb, idx_j, mono_j, weight_j = shells[j]
                block = density[np.ix_(idx_i, idx_j)]
                block = weight_i.T @ block @ weight_j * (1.0 if i == j else 2.0)
                largest = float(np.abs(block).max())
                if largest == 0.0:
                    continue
                p = a + b
                separation = centre_i - centre_j
                squared = float(separation @ separation)
                size = largest * 2.0 * math.pi / p
                if la + lb > 0:
                    size *= (1.0 + math.sqrt(squared) + 1.0 / math.sqrt(p)) ** (la + lb)
                if size * math.exp(-a * b / p * squared) < _THRESHOLD:
                    continue
                centre = (a * centre_i + b * centre_j) / p
                mb = np.array(mono_j)[None, :, :]
                ex, ey, ez = (
                    _hermite(la, lb, a, b, separation[k])[
                        ma[..., k], mb[..., k], : la + lb + 1
                    ]
                    for k in range(3)
                )
                cube = np.einsum(
                    "ab,abt,abu,abv->tuv",
                    block,
                    ex,
                    ey,
                    ez,
                    optimize=True,
                )
                key = (la + lb, round(p, 9), *np.round(centre, 9))
                if key in terms:
                    terms[key][2] += cube
                else:
                    terms[key] = [p, centre, cube]

        # Include .wfx EDF core density functions: sum_k c_k exp(-a_k |r - R_k|^2).
        for center_idx, exp, coeff in zip(
            wfn.core_centers, wfn.core_exponents, wfn.core_coefficients
        ):
            p = float(exp)
            c = float(coeff)
            if p <= 0.0 or c == 0.0:
                continue
            centre = wfn.coords[int(center_idx)]
            cube = np.array([[[c]]], dtype=float)
            key = (0, round(p, 9), *np.round(centre, 9))
            if key in terms:
                terms[key][2] += cube
            else:
                terms[key] = [p, centre, cube]

        groups = {}
        for (order, *_rest), term in terms.items():
            groups.setdefault(order, []).append(term)
        return {
            order: (
                np.array([t[0] for t in found]),
                np.array([t[1] for t in found]),
                np.array([[t[2][tuv] for tuv in _indices(order)] for t in found]),
            )
            for order, found in groups.items()
        }

    @staticmethod
    def _step(order, count):
        """Hermite centres of one task for *count* points."""
        return max(1, _BLOCK // max(1, count) // (1 + order // 3))

    def _task_count(self, count):
        return sum(
            math.ceil(len(exps) / self._step(order, count))
            for order, (exps, _centres, _coeffs) in self._groups.items()
        )

    def _tasks(self, count):
        for order, (exps, centres, coeffs) in self._groups.items():
            step = self._step(order, count)
            for i in range(0, len(exps), step):
                part = slice(i, i + step)
                yield order, exps[part], centres[part], coeffs[part]

    def _electronic(self, points, order, exps, centres, coeffs):
        """Contribution of some Hermite Gaussians: 2 pi / p times d_tuv R_tuv."""
        delta = centres[:, None, :] - points[None, :, :]
        t = exps[:, None] * np.einsum("mnk,mnk->mn", delta, delta)
        f = boys(order, t, self._table)
        levels = [f[m] * ((-2.0 * exps) ** m)[:, None] for m in range(order + 1)]
        total = {(0, 0, 0): levels}
        x, y, z = delta[..., 0], delta[..., 1], delta[..., 2]
        result = np.einsum("m,mn->n", coeffs[:, 0] * 2.0 * math.pi / exps, levels[0])
        for column, (i, j, k) in enumerate(_indices(order)):
            if column == 0:
                continue
            if i:
                axis, n, low, lower = x, i, (i - 1, j, k), (i - 2, j, k)
            elif j:
                axis, n, low, lower = y, j, (i, j - 1, k), (i, j - 2, k)
            else:
                axis, n, low, lower = z, k, (i, j, k - 1), (i, j, k - 2)
            rows = []
            for m in range(order - (i + j + k) + 1):
                value = axis * total[low][m + 1]
                if n > 1:
                    value += (n - 1) * total[lower][m + 1]
                rows.append(value)
            total[(i, j, k)] = rows
            result += np.einsum(
                "m,mn->n", coeffs[:, column] * 2.0 * math.pi / exps, rows[0]
            )
        return result

    def evaluate(self, points, progress=None, workers=1):
        """V at *points* (N, 3) in Hartree per unit charge (a.u.).

        *progress(fraction)* may return False to stop; the result is then None.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if len(points) == 0:
            return np.zeros(0, dtype=float)
        potential = np.zeros(len(points), dtype=float)
        nonzero = self.charges != 0.0
        if nonzero.any():
            for start in range(0, len(points), 2000):
                part = points[start : start + 2000]
                distance = np.linalg.norm(
                    part[:, None, :] - self.nuclei[None, nonzero, :], axis=2
                )
                with np.errstate(divide="ignore"):
                    potential[start : start + 2000] = (
                        self.charges[nonzero] / distance
                    ).sum(axis=1)
        chunks = [slice(i, i + 2000) for i in range(0, len(points), 2000)]
        total = sum(self._task_count(len(points[chunk])) for chunk in chunks)
        # Made on demand: a fine cube has tens of millions of them.
        jobs = (
            (chunk, task)
            for chunk in chunks
            for task in self._tasks(len(points[chunk]))
        )
        done = 0
        with ThreadPoolExecutor(max(1, workers)) as pool:
            while batch := list(islice(jobs, 8 * max(1, workers))):
                parts = pool.map(
                    lambda job: self._electronic(points[job[0]], *job[1]), batch
                )
                for (chunk, _task), part in zip(batch, parts):
                    potential[chunk] -= part
                done += len(batch)
                if progress is not None and progress(done / total) is False:
                    return None
        return potential
