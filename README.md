# ESP Analyzer

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25703812.svg)](https://doi.org/10.5281/zenodo.25703812)
[![MoleditPy](https://img.shields.io/badge/MoleditPy->=5.0.0-3577F7)](https://github.com/HiroYokoyama/python_molecular_editor)
[![CI](https://github.com/HiroYokoyama/moleditpy_esp_analyzer/actions/workflows/test.yml/badge.svg)](https://github.com/HiroYokoyama/moleditpy_esp_analyzer/actions/workflows/test.yml)
[![GitHub Release](https://img.shields.io/github/v/release/HiroYokoyama/moleditpy_esp_analyzer)](https://github.com/HiroYokoyama/moleditpy_esp_analyzer/releases)
[![GitHub Downloads](https://img.shields.io/github/downloads/HiroYokoyama/moleditpy_esp_analyzer/total)](https://github.com/HiroYokoyama/moleditpy_esp_analyzer/releases)
[![Python](https://img.shields.io/badge/python->=3.9-blue)](https://www.python.org/)
![License](https://img.shields.io/badge/license-LGPL--3.0--or--later-blue)

MoleditPy plugin for exact quantum-mechanical electrostatic potential (ESP) analysis from AIMPAC wavefunction files (`.wfn`, `.wfx`).

![3D ESP Isosurface of Benzene](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_esp_analyzer/main/img/esp_3d.png)

## Features

- Reads `.wfn` and `.wfx` wavefunction files (s to g Cartesian Gaussians, including `.wfx` EDF core densities for ECP calculations).
- Evaluates the exact electrostatic potential analytically via McMurchie–Davidson Hermite Gaussian expansion and Boys functions:
  `V(r) = Σ_A Z_A / |r - R_A| - ∫ ρ(r') / |r - r'| dr'`
- Builds electron-density isosurfaces (default ρ = 0.001 a.u.) directly from the wavefunction and maps V(r) onto the 3D surface in MoleditPy.
- Computes quantitative molecular surface statistics (surface area, V_min, V_max, V̄_S, V̄_S⁺, V̄_S⁻, variance σ²_tot, balance parameter ν, internal charge separation Π) and locates local surface maxima and minima.
- Interactive 3D visualization controls: colormap, units (`a.u.` or `kcal/mol`), auto/manual color range, opacity, and markers of the extrema (**Show extrema markers**, off by default).
- Export of surface statistics and extrema to CSV, and 3D ESP or electron-density grids to standard Gaussian `.cube` files.

## Usage

1. Generate a `.wfn` or `.wfx` file (e.g. `orca_2aim name` for ORCA, `Output=WFN`/`Output=WFX` for Gaussian).
2. Choose **Analysis ▸ Wavefunction ▸ ESP Analyzer...** in MoleditPy (if you already opened a `.wfn`/`.wfx` file via WFN/WFX Opener, it is loaded automatically).
3. Click **Open WFN/WFX File...** (if not auto-loaded) and click **Calculate ESP**.

## License

LGPL-3.0-or-later. See [LICENSE](LICENSE), [COPYING](COPYING), and [LICENSING.md](LICENSING.md).

## Verification

Compared with Multiwfn 3.8(dev), update of 8 December 2024, on the same wavefunctions (ORCA,
Gaussian, PySCF, GAMESS): closed and open shells, cations, anions, MP2, ECPs, ten metal
complexes, three f-block compounds and molecules of up to 78 atoms. V(r) agrees to 8 × 10⁻⁷ a.u. at single points (HI with EDF core density: 4 × 10⁻⁵ a.u.
on the surface, because Multiwfn leaves EDF out of V). On the ρ = 0.001 a.u. surface at the same grid
spacing, the area agrees to 0.05 %, V_min and V_max to 2 × 10⁻⁴ a.u., Π to 0.2 %, σ²_tot to 1.1 %, V̄_S⁺
and V̄_S⁻ to 2.3 %, and ν to 0.007. The surfaces from ρ = 0.0004 to 0.01 a.u. were compared for six molecules. Published potentials at the halogen atoms of 15 small
molecules (M06-2X/6-311G(d)) are reproduced within 0.7 kcal/mol. Tables, reasons and what was not compared: [tests/README.md](tests/README.md).
