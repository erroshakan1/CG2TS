> **Note**
>
> This repository contains a modified version of the original CG2TS implementation by G.J. Agur Sevink and co-workers. Please cite the original CG2TS publication when using this software in scientific work. > https://pubs.acs.org/doi/full/10.1021/acs.jctc.4c00082

# CG2TS v4 — Membrane Defect Analysis Tool

Coarse-Grained to Triangulated Surface (CG2TS) extracts and analyzes membrane packing defects from molecular dynamics trajectories.

Quick start
-----------
1. Install dependencies (use a virtual environment):

```bash
pip install -r requirements.txt
```

2. Run in headless mode:

```bash
python CG2TS_v4.py --tpr md.tpr --xtc md.xtc --savedir ./results --no-gui
```

Notes
-----
- Default cutoff for leaflet separation: 15.0 Å. This value works well for most room-temperature fluid-phase systems. If the two leaflets appear merged or overlapping in visualizations, reduce the `--leaflet-cutoff` (for example, try 12 Å):

```bash
python CG2TS_v4.py --tpr md.tpr --xtc md.xtc --leaflet-cutoff 12 --savedir ./results
```

Ubuntu / Qt GUI errors
----------------------
On some Ubuntu systems running PyQt/Qt-based viewers you may see errors about the Qt platform plugin or XDG session type. Set these environment variables before launching the GUI to avoid the errors:

```bash
export QT_QPA_PLATFORM=xcb
export XDG_SESSION_TYPE=x11
```

Contact
-------
h.camoglu@outlook.com
>>>>>>> 8ad2e6b (Initial import: selected files for CG2TS_v4)

## Acknowledgements

This project is based on the original **CG2TS** methodology and implementation developed by G.J. Agur Sevink and co-workers.

If you use this software in scientific work, please cite the original publication:

> Sevink, G.J.A., *Analyzing Lipid Membrane Defects via a Coarse-Grained to Triangulated Surface Map: The Role of Lipid Order and Local Curvature in Molecular Binding*. Journal of Chemical Theory and Computation (2024).  
> https://pubs.acs.org/doi/full/10.1021/acs.jctc.4c00082

Original implementation:
https://github.com/Asevink/Codes/blob/main/CG2TS.ipynb

This repository contains a modified and extended version of the original implementation. Major modifications include code restructuring, a standalone Python application, command-line support, GUI integration, and additional analysis features.
