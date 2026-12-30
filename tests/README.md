# Test data and notices

## Sample outputs

The files in `sample_outputs/` come from calculations of small textbook molecules (water,
its dimer, benzene, cubane, BiH₃ and hydrogen iodide) made with ORCA 6.1.1, Gaussian 16 and
GAMESS:

| Files | Origin |
|---|---|
| other `*.wfn` | written by `orca_2aim` from the converged orbitals |
| `caffeine.wfn.gz` | caffeine, B3LYP-D3/def2-SVP, optimized, by `orca_2aim`; compressed |
| `gaussian_h2o_mp2.wfn` | written by Gaussian, natural orbitals of the relaxed MP2 density of water |
| `gamess_bih3_sbkjc.wfn` | written by GAMESS, BiH₃ with an ECP and no core density |
| `gaussian_hi_lanl2dz.wfx` | written by Gaussian (`Output=WFX`), B3LYP/LANL2DZ with EDF core density |

`test_fixture_privacy.py` checks that they name no user, machine or path.

The automated tests verify Boys functions F₀…F₈, the analytical 1s Gaussian
potential, Poisson's equation ∇²V(r) = 4πρ(r), six-fold
symmetry of benzene, and ECP+EDF neutrality.

## Validation

Measured on 2026-12-30 with the code of this repository. Reference: Multiwfn 3.8(dev), update of
8 December 2024, run on the same wavefunction files. No code of Multiwfn is included in or
distributed with this plugin, and its author has not reviewed or endorsed it. The wavefunctions
come from ORCA 6.1.1, Gaussian 16, PySCF and GAMESS; only some of them are in `sample_outputs/`.

### Potential at single points

V(r) at 120 points for each molecule, 20 each at 0.1, 0.5, 1, 2, 4 and 8 bohr from randomly
chosen nuclei. Largest deviation from Multiwfn (main function 5, total ESP) in a.u.:

| Molecule | Level | Largest deviation |
|---|---|---|
| Water | RHF/6-31G(d) | 2 × 10⁻⁸ |
| Water (s to g functions) | RHF/cc-pVQZ | 2 × 10⁻⁸ |
| Water, ozone | MP2(Full)/6-311++G(d,p), relaxed density | 2 × 10⁻⁸, 4 × 10⁻⁸ |
| Water dimer | RHF/6-311++G(d,p) | 3 × 10⁻⁸ |
| Benzene | RHF/6-31G(d) | 6 × 10⁻⁸ |
| CH₂, triplet | UHF/6-31G(d) | 1 × 10⁻⁸ |
| Formaldehyde cation and anion | UB3LYP/6-31+G(d) | 3 × 10⁻⁸ |
| HI without EDF, BiH₃ | B3LYP/LANL2DZ, SBKJC (ECP) | 8 × 10⁻⁹ |
| Ni(CO)₄, ferrocene | PBE0/def2-SVP | 2 × 10⁻⁷, 1 × 10⁻⁷ |
| [Mn(H₂O)₆]²⁺ | UPBE0/def2-SVP | 2 × 10⁻⁷ |
| TcO₄⁻, YCl₃, [Co(CN)₆]³⁻ | PBE-DKH/DKH-def2-SVP | 2 × 10⁻⁷ |
| ReO₄⁻, OsO₄ | PBE-DKH/DKH-def2-SVP | 4 × 10⁻⁷ |
| [IrCl₆]³⁻ | PBE-DKH/DKH-def2-SVP | 5 × 10⁻⁷ |
| LaCl₃, GdCl₃, CeF₄ (ECP), at 800 vertices of the surface | PBE/def2-TZVP | 8 × 10⁻⁷ |
| [PdCl₄]²⁻ (s to g functions, ECP) | B3LYP/def2-QZVPP | 1 × 10⁻⁷ |

HI with EDF (`gaussian_hi_lanl2dz.wfx`) is different by design. Multiwfn leaves the EDF core
density out of V(r); this plugin includes it together with the full nuclear charge. On the
ρ = 0.001 surface the two differ by up to 4.4 × 10⁻⁵ a.u. (0.03 kcal/mol), because the most
diffuse EDF function reaches that far; near the nucleus they differ completely. Without the EDF
functions, this plugin agrees with Multiwfn to 3 × 10⁻⁷ a.u. An earlier version of this text said
that the two agree to 10⁻⁷ a.u. on the surface; that was wrong.

### Surface analysis

ρ = 0.001 a.u., grid spacing 0.25 bohr in both programs (main function 12 of Multiwfn). Each cell
is **plugin / Multiwfn**. V̄⁺, V̄⁻, Π, V_min and V_max are in 10⁻³ a.u., σ² in 10⁻⁶ a.u.²; the last
two columns count the surface extrema.

| Molecule | Level | Area (Å²) | V̄⁺ | V̄⁻ | σ²₊ | σ²₋ | ν | Π | V_min | V_max | Maxima | Minima |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Water dimer | RHF/6-311++G(d,p) | 78.07 / 78.07 | 39.06 / 39.01 | −35.21 / −35.27 | 661.2 / 662.9 | 481.5 / 480.6 | 0.244 / 0.244 | 37.14 / 37.15 | −74.21 / −74.20 | 88.90 / 88.86 | 3 / 3 | 2 / 2 |
| Benzene | RHF/6-31G(d) | 124.63 / 124.63 | 12.97 / 12.98 | −16.53 / −16.53 | 39.0 / 39.1 | 96.4 / 96.5 | 0.205 / 0.205 | 14.64 / 14.64 | −32.82 / −32.82 | 23.26 / 23.28 | 6 / 8 | 2 / 7 |
| Water | MP2(Full)/6-311++G(d,p), relaxed density | 46.11 / 46.12 | 39.47 / 39.56 | −34.66 / −34.60 | 407.9 / 406.1 | 295.0 / 296.9 | 0.244 / 0.244 | 37.11 / 37.11 | −59.68 / −59.69 | 70.65 / 70.65 | 2 / 2 | 1 / 1 |
| HCl | RHF/def2-TZVP | 56.93 / 56.93 | 28.36 / 27.72 | −12.22 / −12.40 | 494.1 / 500.9 | 28.4 / 26.7 | 0.051 / 0.048 | 18.98 / 18.99 | −17.94 / −17.94 | 73.62 / 73.63 | 2 / 2 | 8 / 28 |
| Formaldehyde | B3LYP/6-31+G(d) | 63.91 / 63.92 | 27.33 / 27.54 | −31.15 / −30.82 | 99.9 / 94.9 | 193.7 / 201.9 | 0.224 / 0.218 | 28.20 / 28.20 | −48.81 / −48.80 | 41.47 / 41.45 | 1 / 1 | 2 / 2 |
| Formaldehyde cation | UB3LYP/6-31+G(d) | 82.12 / 82.12 | — | −195.10 / −195.10 | 0.0 / 0.0 | 437.6 / 437.7 | 0.000 / 0.000 | 18.88 / 18.88 | −225.24 / −225.20 | −156.18 / −156.18 | 4 / 9 | 5 / 5 |
| Formaldehyde anion | UB3LYP/6-31+G(d) | 56.02 / 56.02 | 254.76 / 254.76 | — | 1182.0 / 1182.3 | 0.0 / 0.0 | 0.000 / 0.000 | 30.34 / 30.34 | 182.46 / 182.48 | 289.95 / 289.97 | 5 / 5 | 5 / 5 |
| CH₃Br | B3LYP/def2-SVP | 86.64 / 86.64 | 19.24 / 19.14 | −15.56 / −15.65 | 54.7 / 56.4 | 43.7 / 42.7 | 0.247 / 0.245 | 17.42 / 17.43 | −22.95 / −22.95 | 29.27 / 29.27 | 5 / 5 | 3 / 3 |
| CH₂, triplet | UHF/6-31G(d) | 52.44 / 52.44 | 13.78 / 13.75 | −10.91 / −10.94 | 68.4 / 68.8 | 30.5 / 30.3 | 0.213 / 0.212 | 12.38 / 12.39 | −18.35 / −18.37 | 29.22 / 29.22 | 2 / 2 | 2 / 2 |
| CH₃ radical | UB3LYP/6-31G(d) | 55.73 / 55.74 | 8.70 / 8.72 | −7.66 / −7.65 | 32.1 / 32.1 | 20.9 / 20.9 | 0.239 / 0.239 | 8.09 / 8.10 | −15.45 / −15.44 | 19.41 / 19.41 | 3 / 3 | 2 / 2 |
| Ozone | MP2(Full)/6-311++G(d,p), relaxed density | 65.99 / 66.00 | 15.18 / 15.13 | −8.29 / −8.32 | 103.7 / 104.2 | 30.1 / 30.0 | 0.174 / 0.174 | 11.98 / 11.98 | −20.15 / −20.14 | 40.44 / 40.46 | 4 / 4 | 5 / 5 |
| HI | B3LYP/LANL2DZ, no EDF | 76.33 / 76.34 | 18.01 / 18.02 | −9.27 / −9.28 | 117.1 / 116.9 | 16.1 / 16.0 | 0.106 / 0.106 | 13.86 / 13.86 | −13.67 / −13.67 | 34.74 / 34.73 | 2 / 2 | 4 / 30 |
| HI | B3LYP/LANL2DZ, with EDF | 76.37 / 76.37 | 18.02 / 17.99 | −9.25 / −9.29 | 116.8 / 117.0 | 16.1 / 15.9 | 0.106 / 0.105 | 13.85 / 13.85 | −13.64 / −13.67 | 34.74 / 34.73 | 2 / 2 | 4 / 31 |
| BiH₃ | SBKJC (ECP) | 90.65 / 90.70 | 13.32 / 13.27 | −4.76 / −4.77 | 83.6 / 83.0 | 8.6 / 8.6 | 0.084 / 0.085 | 9.66 / 9.64 | −14.38 / −14.40 | 35.04 / 34.83 | 4 / 4 | 4 / 4 |
| Ni(CO)₄ | PBE0/def2-SVP | 158.70 / 158.70 | 12.88 / 12.90 | −8.21 / −8.19 | 32.7 / 32.5 | 18.7 / 18.8 | 0.231 / 0.232 | 10.06 / 10.06 | −15.09 / −15.12 | 20.13 / 20.15 | 12 / 19 | 8 / 8 |
| TcO₄⁻ | PBE-DKH/DKH-def2-SVP | 106.96 / 106.96 | — | −179.69 / −179.69 | 0.0 / 0.0 | 32.6 / 32.7 | 0.000 / 0.000 | 3.92 / 3.93 | −184.92 / −184.94 | −155.58 / −155.53 | 8 / 8 | 12 / 12 |
| YCl₃ | PBE-DKH/DKH-def2-SVP | 145.14 / 145.14 | 50.02 / 49.95 | −12.40 / −12.41 | 2714.0 / 2715.8 | 21.7 / 21.6 | 0.008 / 0.008 | 31.88 / 31.89 | −17.15 / −17.15 | 224.97 / 225.02 | 2 / 2 | 6 / 6 |
| Naphthalene | B3LYP-D3/def2-SVP | 173.53 / 173.54 | 11.90 / 11.91 | −13.36 / −13.35 | 31.0 / 30.9 | 47.1 / 47.2 | 0.239 / 0.239 | 12.55 / 12.55 | −22.59 / −22.58 | 20.36 / 20.36 | 12 / 12 | 9 / 10 |
| Aspirin | B3LYP-D3/def2-SVP | 203.02 / 203.02 | 15.68 / 15.69 | −20.63 / −20.63 | 174.2 / 174.3 | 273.7 / 273.9 | 0.238 / 0.238 | 18.11 / 18.11 | −58.99 / −59.01 | 77.35 / 77.42 | 11 / 12 | 6 / 8 |
| Benzene dimer | B3LYP-D3/def2-SVP | 215.17 / 215.17 | 9.65 / 9.65 | −11.73 / −11.74 | 21.7 / 21.7 | 70.3 / 70.2 | 0.180 / 0.180 | 10.24 / 10.24 | −27.76 / −27.76 | 17.82 / 17.83 | 12 / 14 | 6 / 8 |
| Caffeine | B3LYP-D3/def2-SVP | 214.11 / 214.11 | 15.70 / 15.70 | −27.59 / −27.62 | 151.8 / 151.8 | 328.6 / 328.4 | 0.216 / 0.216 | 19.20 / 19.20 | −60.07 / −60.07 | 50.23 / 50.27 | 11 / 13 | 9 / 9 |
| Tetraphenylporphyrin (78 atoms) | BP86/def2-SVP | 631.28 / 631.27 | 10.49 / 10.49 | −13.81 / −13.82 | 34.0 / 34.1 | 69.8 / 69.7 | 0.220 / 0.221 | 12.13 / 12.13 | −45.09 / −45.08 | 21.63 / 21.65 | 34 / 36 | 24 / 24 |

Largest deviations: area 0.05 % (BiH₃; 0.01 % otherwise), Π 0.2 %, V_min 4 × 10⁻⁵ a.u., V_max
2 × 10⁻⁴ a.u. (BiH₃) and 7 × 10⁻⁵ a.u. otherwise (0.04 kcal/mol), σ²_tot 1.1 %, V̄⁺ and V̄⁻
2.3 %, σ²₊ and σ²₋ 6.6 %, ν 0.0070 (3 % for formaldehyde, 7 % for HCl). The reasons:

- **V̄⁺, V̄⁻, σ²₊, σ²₋ and ν** depend on which triangles count as positive. Both programs assign a
  whole triangle by its mean value, so triangles across V = 0 fall on either side by chance. The
  deviation is that of the grid: for HCl, Multiwfn itself gives ν = 0.0480, 0.0485 and 0.0484 at
  0.25, 0.15 and 0.10 bohr, and for formaldehyde 0.2175, 0.2193 and 0.2209.
- **Number of extrema**: where symmetry makes a whole ring or plane of the surface equivalent (HCl,
  HI, the π face of benzene, the CH₂ side of the formaldehyde cation), every vertex pattern gives
  some extrema, and their number means nothing in either program; their values agree. This plugin
  reports fewer, because a point must be extreme within 0.8 Å. For Ni(CO)₄, Multiwfn also gives 12
  maxima at 0.15 bohr. The 0.8 Å rule can hide a real but very shallow extremum: Multiwfn finds two
  maxima at the H atoms of the formaldehyde cation, 0.05 kcal/mol above their surroundings, that
  are missing here.
- **EDF** (HI): see above.

The vertices of the contour are moved onto the isosurface (Newton steps on ln ρ). Up to 0.1.7 they
were not, which gave 0.2 to 0.5 % too much area, V_max up to 1 % off and sometimes two minima
instead of one at the oxygen atom of water.

### Other isovalues

The water dimer, formaldehyde, HCl, benzene, water (MP2) and CH₃Br were also compared at ρ = 0.0004, 0.002 and
0.01 a.u. (some also at 0.0001 and 0.1). V agrees within 4 × 10⁻⁶ a.u. at the vertices of Multiwfn, and the areas within
0.01 %. For the water dimer (units as above, plugin / Multiwfn):

| ρ | Area (Å²) | V̄⁺ | V̄⁻ | ν | Π | V_min | V_max |
|---|---|---|---|---|---|---|---|
| 0.0004 | 91.26 / 91.27 | 32.53 / 32.54 | −29.23 / −29.24 | 0.248 / 0.248 | 30.82 / 30.82 | −63.17 / −63.15 | 68.78 / 68.79 |
| 0.002 | 68.22 / 68.23 | 45.46 / 45.57 | −41.35 / −41.26 | 0.233 / 0.234 | 43.45 / 43.47 | −84.21 / −84.18 | 113.69 / 113.56 |
| 0.01 | 46.26 / 46.27 | 80.74 / 80.79 | −55.38 / −55.37 | 0.177 / 0.177 | 68.44 / 68.48 | −108.34 / −108.34 | 233.47 / 233.81 |

Closer to the nuclei V changes faster along the surface, so quantities taken from the mesh depend more on the grid:
at ρ = 0.01, ν of HCl is 0.0034 / 0.0027 at 0.25 bohr and 0.0031 / 0.0032 at 0.10 bohr.

### Published values

Extreme potential on the extension of the bond A−X, on the side of X, ρ = 0.001 a.u., in
kcal/mol, compared with P. Politzer, J. S. Murray, *Inorganics* **7**, 71 (2019),
[doi:10.3390/inorganics7060071](https://doi.org/10.3390/inorganics7060071), Tables 1 and 3
(M06-2X/6-311G(d), WFA-SAS program). Here: Gaussian 16, geometry optimized at the same level,
spacing 0.15 bohr.

| Molecule | X | Plugin | Published |
|---|---|---|---|
| F₂ | F | 11.2 | 11.2 |
| Cl₂ | Cl | 25.8 | 25.5 |
| Br₂ | Br | 29.5 | 29.2 |
| ClF | Cl | 45.4 | 45.0 |
| ClF | F | −8.2 | −8.2 |
| BrF | Br | 53.7 | 53.0 |
| BrCl | Br | 36.2 | 35.6 |
| BrCl | Cl | 19.5 | 19.2 |
| HF | F | −28.1 | −28.1 |
| HCl | Cl | 5.5 | 5.5 |
| HBr | Br | 13.5 | 13.4 |
| LiF | F | −67.7 | −67.6 |
| LiCl | Cl | −43.4 | −43.1 |
| CH₃F | F | −24.9 | −24.7 |
| CH₃Cl | Cl | −1.0 | −0.9 |
| CH₃Br | Br | 5.8 | 5.7 |
| SiH₃Cl | Cl | −5.8 | −5.9 |

The largest deviation is 0.7 kcal/mol (BrF). Its cause was not examined; grid, geometry and
integration settings of the published work are not known in detail.

### Not compared

Cube files read by Multiwfn, functions beyond g, and molecules of more than 78 atoms. The molecular volume is not reported by the plugin.

### Automated tests

`test_esp.py` holds single numbers printed by Multiwfn for water, the water dimer (four isovalues), HI
and caffeine (`test_*_with_multiwfn`); the program itself is not needed to run it.

Multiwfn asks to be cited wherever it is used:

- T. Lu, F. Chen, *J. Comput. Chem.* **33**, 580–592 (2012),
  [doi:10.1002/jcc.22885](https://doi.org/10.1002/jcc.22885)
- T. Lu, *J. Chem. Phys.* **161**, 082503 (2024),
  [doi:10.1063/5.0216272](https://doi.org/10.1063/5.0216272)
