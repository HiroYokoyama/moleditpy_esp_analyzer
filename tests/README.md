# Test data and notices

## Sample outputs

The files in `sample_outputs/` come from calculations of small textbook molecules (water,
its dimer, benzene, and hydrogen iodide with LANL2DZ ECP + EDF) made with ORCA 6.1.1 and
Gaussian 16:

| Files | Origin |
|---|---|
| `*.wfn` | written by `orca_2aim` from the converged orbitals |
| `gaussian_hi_lanl2dz.wfx` | written by Gaussian (`Output=WFX`), B3LYP/LANL2DZ with EDF core density |

`test_fixture_privacy.py` checks that they name no user, machine or path.

The automated tests verify Boys functions F₀…F₈, the analytical 1s Gaussian
potential, Poisson's equation ∇²V(r) = 4πρ(r), six-fold
symmetry of benzene, and ECP+EDF neutrality. None of them needs or contains output of
Multiwfn.

## Notice: comparison with Multiwfn

During development the total electrostatic potential V(r) of water
(`h2o_631gd.wfn`, RHF/6-31G(d)) was also compared, by hand, with Multiwfn 3.8(dev), update
of 8 December 2024. No code of Multiwfn is included in or distributed with this plugin, and
its author has not reviewed or endorsed it.

| System | Point (bohr) | This plugin (v0.0.4, a.u.) | Multiwfn (a.u.) | |Δ| (a.u.) |
|---|---|---|---|---|
| Water (`h2o_631gd.wfn`) | `(0.0, 0.0, -1.5)` | +0.23049078 | +0.23049079 | 1.4 × 10⁻⁸ |
| Water (`h2o_631gd.wfn`) | `(0.0, 1.5, 1.0)` | +0.08342602 | +0.08342604 | 1.5 × 10⁻⁸ |
| Water (`h2o_631gd.wfn`) | `(1.0, 0.5, -0.5)` | +0.35444756 | +0.35444757 | 1.4 × 10⁻⁸ |
| Benzene (`benzene.wfn`) | `(0.0, 0.0, 0.0)` | +0.1517720 | +0.1517720 | 5.1 × 10⁻⁸ |
| Benzene (`benzene.wfn`) | `(0.0, 0.0, 2.5)` | −0.0229244 | −0.0229244 | 5.4 × 10⁻⁸ |
| Benzene (`benzene.wfn`) | `(5.5, 0.0, 0.0)` | +0.4149949 | +0.4149949 | 4.2 × 10⁻⁸ |
| Cubane (`cubane.wfn`) | `(0.0, 0.0, 0.0)` | +0.2786610 | +0.2786611 | 6.8 × 10⁻⁸ |
| Cubane (`cubane.wfn`) | `(3.5, 3.5, 3.5)` | +0.0885421 | +0.0885421 | 5.3 × 10⁻⁸ |
| HI ECP+EDF (`gaussian_hi_lanl2dz.wfx`) | `(0.0, 0.0, -4.0)` | +0.0174974 | +0.0174973 | 1.3 × 10⁻⁷ |

Note: for `gaussian_hi_lanl2dz.wfx` (ECP + EDF), outside the iodine core (such as on the
ρ = 0.001 a.u. vdW surface) this plugin and Multiwfn agree to 10⁻⁷ a.u.; deep inside the
iodine core, this plugin evaluates the full nuclear charge plus EDF core electrons whereas
Multiwfn's point ESP uses the valence effective nuclear charge.

Multiwfn asks to be cited wherever it is used:

- T. Lu, F. Chen, *J. Comput. Chem.* **33**, 580–592 (2012),
  [doi:10.1002/jcc.22885](https://doi.org/10.1002/jcc.22885)
- T. Lu, *J. Chem. Phys.* **161**, 082503 (2024),
  [doi:10.1063/5.0216272](https://doi.org/10.1063/5.0216272)
