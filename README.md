# EV Battery Casing Materials Selection & Multi-Physics FEA

Portfolio case study: [https://aloysiuspaulwidjaja.github.io/#/ev-battery-fea](https://aloysiuspaulwidjaja.github.io/#/ev-battery-fea)

## Overview

This repository contains the reproducible Python scripts and publication figures for the materials selection and multi-physics finite element verification of a **2.38 kg zonal hybrid** hand-swappable electric two-wheeler battery enclosure (**72 V, 2.0 kWh**, 20S6P 21700 Li-ion cell array, **170 × 230 × 320 mm** envelope).

The final architecture combines:
- **Structural shell (Zone 1 — lower bay, passive cooling):** 2.0 mm bare anodized Al 6061-T6.
- **Thermal runaway shield (Zone 2 — upper rider-facing headspace):** 12 mm silica aerogel blanket and 0.5 mm phlogopite mica inner liner, isolated from Zone 1 by a 3 mm silicone thermal break.

### Methodology

1. **Multi-Objective Ashby Screening (`scripts/fme_pub_charts.py`):** Evaluates 20 candidate materials across metals, polymers, elastomers, ceramics, glasses, composites, and liners against hard constraints F1–F7 (bending stiffness, compressive buckling, drop/crash strength, fracture toughness, passive steady-state cooling, 5-minute thermal runaway containment, and 72 V electrical isolation). Monolithic candidates hit an empty Ashby region driven by a >160× conflict between high thermal conductivity (normal cooling) and low thermal diffusivity (runaway delay). Spatial zoning resolves this conflict by decoupling Zone 1 conduction from Zone 2 thermal insulation.
2. **1D Transient Runaway Sizing, Monte Carlo Pareto & Lifecycle CO₂ (`scripts/fme_charts_567.py`):**
   - Solves the 1D multi-layer implicit finite-volume heat equation (0.5 mm mica + variable aerogel + 2.0 mm Al 6061-T6) under a 700 °C internal fault with external convection `h = 10 W/(m²·K)` and `T₀ = 40 °C`.
   - Runs a 10,000-sample correlated Monte Carlo analysis (mass vs. unit cost and embodied CO₂ with 95% confidence ellipses) comparing feasible zonal hybrids (primary and 70% recycled Al 6061-T6) against infeasible monolithic contenders.
   - Evaluates cumulative lifecycle CO₂ over 50,000 km for a coal-intensive grid (0.85 kg CO₂/kWh) versus a renewable grid (0.05 kg CO₂/kWh).
3. **Simcenter Nastran Multi-Physics FEA Verification:** Quasi-static structural (SOL 101), steady-state thermal (SOL 153), and transient thermal runaway (SOL 159) analyses, complemented by closed-form LEFM and Bryan plate buckling checks.

### Verification Summary

| Criterion | Method | Limit | Verified Result | Margin / SF | Status |
| --- | --- | --- | --- | --- | --- |
| Road vibration stiffness (5g, F1) | NX SOL 101 | δ ≤ 1.00 mm | 0.910 mm (32.62 MPa von Mises) | 9% margin (SF = 8.5) | PASS |
| Crash shock (28g, F3) | NX SOL 101 (5.6×) | σ < 276 MPa | 182.7 MPa von Mises | SF = 1.51 | PASS |
| 1.0 m concrete drop (IEC 62133-2 / UL 2271, F3) | NX SOL 101 | σ < 276 MPa | 139.70 MPa von Mises (2.389 mm elastic base deflection) | SF = 1.98 | PASS |
| Fracture toughness / YBB (0.5 mm scratch, F4) | Analytical LEFM | K_I < 29 MPa·m¹/² | K_I = 6.20 MPa·m¹/² | 4.7× below K_1C | PASS |
| Wall clamping buckling (1,000 N, F2) | Analytical (Bryan) | λ₁ ≥ 2.0 | λ₁ ≫ 20 | Non-governing | PASS |
| Passive cooling, 85 W peak load (F5) | NX SOL 153 | ΔT_wall < 3.0 K | ΔT_wall < 0.1 K (Zone 1: 88.6 °C, Zone 2: 42.0 °C) | >30× conduction margin | PASS |
| 5-min thermal runaway, 700 °C fault (F6) | NX SOL 159 (UN GTR 20 / GB 38031) | T_out ≤ 70 °C | 58.26 °C outer wall (0.80% vs. 1D model at 57.8 °C) | 11.74 °C margin | PASS |
| Thermal expansion stress | Analytical (from FEA) | Δσ < 276 MPa | 44.37 MPa | SF = 6.22 | PASS |

## Key Figures

### Correlated Monte Carlo Pareto Trade-Off (N = 10,000)

![Monte Carlo Pareto trade-off comparing enclosure mass against unit cost and embodied CO2 with 95% confidence ellipses](figures/ashby_and_pareto/Chart6_MonteCarlo_Pareto_final.png)

### 1D Multi-Layer Thermal Runaway Sweep (700 °C Fault)

![1D transient thermal runaway temperature history comparing monolithic materials and zonal hybrid aerogel thicknesses](figures/ashby_and_pareto/Chart5_Runaway_1D_Sweep_final.png)

### Zonal Hybrid CAD Cutaway

![CAD cutaway of the 2.38 kg zonal hybrid EV battery enclosure showing Al 6061-T6 shell, silicone thermal break, and Zone 2 aerogel/mica liner](figures/fea/01_CAD_Cutaway.png)

### 5-Minute Thermal Runaway FEA Contour (SOL 159 Cutoff)

![Simcenter Nastran SOL 159 thermal runaway contour showing outer wall held at 58.26 °C under 700 °C internal exposure](figures/fea/09_Thermal_300s_FEA_Hybrid_Cutoff.png)

## Repository Structure

```text
.
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── scripts/
│   ├── fme_pub_charts.py
│   └── fme_charts_567.py
└── figures/
    ├── ashby_and_pareto/
    │   ├── Chart1_YoungsModulus_Density.png
    │   ├── Chart2_Strength_Density.png
    │   ├── Chart3_FractureToughness_Modulus.png
    │   ├── Chart4A_TConductivity_Resistivity.png
    │   ├── Chart4B_TConductivity_TDiffusivity.png
    │   ├── Chart5_Runaway_1D_Sweep_final.png
    │   ├── Chart6_MonteCarlo_Pareto_final.png
    │   └── Chart7_Grid_CO2_Crossover_final.png
    └── fea/
        ├── 01_CAD_Cutaway.png
        ├── 01B_CAD.png
        ├── 03_Vib_Disp_Al6061.png
        ├── 03b_Vib_Stress_Al6061.png
        ├── 05_Drop_Disp_Al6061.png
        ├── 05_Drop_Stress_Al6061.png
        ├── 09_Thermal_FEA_300s_Hybrid.png
        ├── 09_Thermal_300s_FEA_Hybrid_Cutoff.png
        ├── 10_Thermal_Steady_85W.png
        └── 10_Thermal_Steady_85W_Cutoff.png
```

Heavy CAD/FEA binaries (`.prt`, `.fem`, `.sim`, `.op2`, `.f04`, `.f06`, `.dat`, `.diag`, `.log`), dense mesh screenshots, office documents, draft plots, and the full project report PDF are excluded from version control.

## Reproducing the Figures

Install the required Python packages and run the scripts from the repository root (or an output directory of your choice):

```bash
pip install -r requirements.txt
python scripts/fme_pub_charts.py
python scripts/fme_charts_567.py
```

Both scripts write `.png` (300 DPI) and `.svg` outputs into the current working directory.

## Collaborators

Aloysius Paul Widjaja, Catherine Kusuma Surya

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
