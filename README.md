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

![ESP Analyzer Dialog](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_esp_analyzer/main/img/esp_dialog.png)

## Features

- Reads `.wfn` and `.wfx` wavefunction files (s to g Cartesian Gaussians, including `.wfx` EDF core densities for ECP calculations).
- Evaluates the exact electrostatic potential analytically via McMurchie–Davidson Hermite Gaussian expansion and Boys functions:
  `V(r) = Σ_A Z_A / |r - R_A| - ∫ ρ(r') / |r - r'| dr'`
- Builds electron-density isosurfaces (default ρ = 0.001 a.u.) directly from the wavefunction and maps V(r) onto the 3D surface in MoleditPy.
- Computes quantitative molecular surface statistics (surface area, V_min, V_max, V̄_S, V̄_S⁺, V̄_S⁻, variance σ²_tot, balance parameter ν, internal charge separation Π) and locates local surface maxima and minima.
- Interactive 3D visualization controls: colormap, units (`a.u.` or `kcal/mol`), auto/manual color range, opacity, and toggleable extrema markers.
- Automatic disk caching of computed surfaces and ESP values keyed by wavefunction file content and parameters.
- Export of surface statistics and extrema to CSV, and 3D ESP or electron-density grids to standard Gaussian `.cube` files.

## License

LGPL-3.0-or-later. See [LICENSE](LICENSE), [COPYING](COPYING), and [LICENSING.md](LICENSING.md).

## Verification

See [tests/README.md](tests/README.md) for test data and independent numerical verification against Multiwfn.
