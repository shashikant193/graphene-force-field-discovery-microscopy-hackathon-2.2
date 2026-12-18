# Graphene Force-Field Discovery (Challenge 2.2)

Code and data for learning interatomic forces in Si-doped graphene from a 50-frame 100 kV HAADF-STEM movie (`Valleti et al., Sci. Adv. 7, eabd5084, 2021`), validated with PBE DFT and MACE-OMAT-0.

## Repository Structure

```text
.
├── data/
│   ├── 3DStack13-1-coord.npy         # 50 frames of 2D C and Si coordinates
│   └── 3DStack13-1-exp.npy           # 50 raw 512x512 HAADF-STEM images
├── analysis/
│   ├── phase_a.py                    # Scale calibration, drift tracking, Si filtering, Boltzmann check
│   ├── tiled.py                      # 16-strip row-by-row drift registration
│   └── __main__.py                   # CLI entry point (`python -m analysis`)
├── ladder/
│   ├── potentials.py                 # Pair Morse, isotropic EAM, and directional Tersoff (PyTorch)
│   ├── step1_patches.py              # 2.15 Å Si-C cutoff, 70/30 site split, 5-shell stacked strain
│   ├── step2_benchmark.py            # Zero-shot benchmark (stiffness, 300 K MD, STEM patches)
│   ├── step3_inverse.py              # 3D Relax-and-Compare fits + MACE readout fine-tuning test
│   ├── step4_curves.py               # Potential energy U(r) and force F(r) curves vs. PBE DFT
│   ├── step5_evolution_beam.py       # 50-frame carbon loss, site etching rates, Si rim enrichment
│   ├── step5b_dynamic_knockon.py     # MACE ballistic NVE MD thresholds + 100 kV knock-on rates
│   ├── step6_low_noise_fit.py        # Denoised STEM feature fit (strain + mean bonds + beam bounds)
│   ├── make_doc_figures.py           # Summary tradeoff and U(r)/F(r) plots
│   └── make_slide2_geometry.py       # 2D STEM top-view vs. 3D DFT side-view geometry plot
├── dft/
│   ├── graphene.py, silicon.py, pore.py   # Structure builders for UrsaDFT-PW (PBE)
│   ├── cc_scan.py, si_scan.py             # Bond-stretch scans and relaxations
│   ├── fit_cc.py, fit_si.py, fit_pbe.py   # Stiffness and equilibrium fits on DFT curves
│   └── cc_scan/, si3_relax/, si3_scan/, si_edge_relax/, si_pore_relax/
├── mlip/
│   └── mace_curves.py                # MACE-OMAT-0 reference U(r), F(r), and motif relaxations
└── graphene_force_field_discovery.ipynb   # Interactive analysis walkthrough
```

## Pipeline Walkthrough

1. **Data cleaning & Boltzmann check (`analysis/`)**
   - Calibrates each frame's honeycomb to graphene's `1.42 Å` C-C bond (`0.1571 Å/px`, removing `4.3%` scan skew).
   - Aligns non-uniform drift across frames in 16 horizontal strips (`76-89%` atom match).
   - Rules out Boltzmann inversion (`3.25 eV/Å²` vs. `46.0 eV/Å²` in DFT) because 33.5 s frames average out thermal motion.
   - Run: `python -m analysis`

2. **Patch extraction & static strain (`ladder/step1_patches.py`)**
   - Filters Si detections for consecutive-frame persistence (`<= 0.40 Å`, yielding 53 clean sites split 70/30 by physical site).
   - Raises the Si-C neighbor cutoff from `1.82 Å` to the true `2.15 Å` radial valley, separating 3-fold interior (`n = 22`), 2-fold edge (`n = 59`), and 4-fold (`n = 21`) Si patches (`r <= 5.6 Å`).
   - Stacks the 22 interior 3-fold Si patches to recover a `+0.141 Å` (`+7.8σ`) outward radial push at Shell 1.

3. **Force-field ladder & inverse fitting (`ladder/step2_benchmark.py`, `step3_inverse.py`, `step6_low_noise_fit.py`)**
   - Compares **Pair Morse** (9 params), **EAM** (14 params), **Tersoff** (5 Si-C params), and **MACE-OMAT-0** (9.06M weights).
   - Fits compact models via **3D Relax-and-Compare** (outer ring `3.2-5.6 Å` fixed, inner core `r <= 3.2 Å` relaxed in 3D, minimizing projected 2D RMSD via Nelder-Mead; Tersoff Hybrid adds a light 3D DFT anchor on Si height and bond length).
   - Fine-tunes only MACE's readout layer (`2,192` weights) on 12 STEM patches for 20 epochs with Adam (`loss = mean(F_xy^2)`), showing a `-26%` drop in graphene bond stiffness with negligible test gain.

4. **100 kV beam etching & dynamic knock-on MD (`ladder/step5_evolution_beam.py`, `step5b_dynamic_knockon.py`)**
   - Measures site-resolved disappearance rates over 50 frames (`-33%` C loss; edge C `9x` faster than bulk C, C next to Si `5.4x` faster, Si `1.54x` enriched on hole edges).
   - Computes ballistic NVE MD knock-on thresholds (`E_d^dyn`) with MACE and 300 K phonon-broadened 100 kV cross sections.

5. **DFT & MLIP curve validation (`dft/`, `mlip/`, `ladder/step4_curves.py`)**
   - Compares `U(r)` and `F(r)` across Tersoff Hybrid, zero-shot MACE-OMAT-0, and independent PBE DFT scans for C-C and 3-fold Si-C bonds.
