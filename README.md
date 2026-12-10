# CG2TS v6 — packing-defect analysis for lipid and lipid/copolymer membranes

> **Note**
>
> This repository contains a modified and extended version of the original
> CG2TS implementation by G. J. Agur Sevink and co-workers. Please cite the
> original publication when using this software in scientific work; see
> [Acknowledgements](#acknowledgements).

CG2TS (Coarse-Grained to Triangulated Surface) maps a coarse-grained membrane
onto a triangulated surface and measures the packing defects on it: regions of
the surface where aliphatic material is exposed rather than covered by polar
groups. The defect-area distribution decays exponentially, and the decay
constant π is the quantity normally reported.

Version 6 extends the method to membranes that contain an amphiphilic
copolymer, and parallelizes the per-frame analysis.

## What is new in v6

**Copolymer beads take part in the analysis.** In earlier versions the leaflet
selection used lipid beads only, so a copolymer chain was never projected onto
the surface even when bead names for it were present in the classification
lists. A chain is now anchored to a leaflet by its junction bead — the
hydrophobic bead bonded to the hydrophilic block — and the whole chain is
projected, so the copolymer both covers the surface and is subject to defect
detection. The classification is given on the command line
(`--peo-names`, `--junction-names`, `--pol-tail-sel`), so the code is not tied
to one polymer architecture.

**Bead radii are derived from the force field.** Every radius in CG2TS is the
Lennard-Jones minimum half-distance

```
R = 2^(1/6) · σ / 2
```

where σ is the Martini σ of that bead paired with the aliphatic tail bead C1.
Pairing against C1 is the relevant choice: a grid point is a defect when tail
material is exposed, so the distance that matters is how far a bead keeps a
tail bead away. Two of the radii inherited from the original implementation
follow this rule exactly:

| class | bead | pair | σ (nm) | R (Å) | in the original |
|---|---|---|---|---|---|
| interface | GL1, GL2 (SN4a) | SN4a–C1 | 0.430 | 2.4133 | 2.413 |
| tail | lipid tails (C1) | C1–C1 | 0.470 | 2.6378 | 2.638 |

The head-group radius does not. 3.4796 Å corresponds to σ = 0.620 nm, the
Martini 2 *IX super repulsive* level once assigned to charged–apolar pairs; in
Martini 3 the Q1–C1 pair is σ = 0.485 nm, that is 2.7220 Å. The original value
is kept as the default, both for comparability with published CG2TS results and
because it is common to every system and so largely cancels when compositions
are compared. It can be changed with `--r-headgroup`.

The copolymer radii are taken from Martini 3, because a copolymer radius is
present only in the hybrid systems and therefore does not cancel:

| class | bead | pair | σ (nm) | R (Å) |
|---|---|---|---|---|
| hydrophilic block | PEO (SN3a) | SN3a–C1 | 0.430 | 2.4133 |
| hydrophobic block | PBD (TC2r, TC4r) | TC2r–C1 | 0.395 | 2.2169 |

Giving PEO the head-group radius instead, as the bead lists of earlier versions
implied, assigns a small SN3a bead the exclusion disc of a charged regular
bead — 3.4796 Å rather than 2.4133 Å, a factor of 2.1 in covered area per bead.
With ten to twenty such beads per chain this is the largest single lever on the
result, which is why the radii are now documented and exposed on the command
line (`--r-peo`, `--r-pbd`).

Polarity class and radius are decided separately: the class says whether a bead
covers the surface, the radius says how much area it covers. A junction bead is
therefore polar, like an interface bead, but keeps the small PBD radius.

**Parallel execution.** Frames are distributed over worker processes
(`--workers`), with a configurable number of threads per worker for the leaflet
and region analysis (`--leaflet-threads`). Visualization is disabled
automatically in parallel mode.

**Leaflet assignment by head→tail direction.** Each molecule is assigned to a
leaflet from the sign of its own head-to-tail vector against a reference
direction, instead of from a neighbour graph. `--leaflet-method z` takes +z as
the reference and is exact for a flat patch; `--leaflet-method radial` takes
the outward radial direction from the centroid of the anchor set and is exact
for a closed vesicle. Both are cutoff-free, assign every anchor, and give a
leaflet population that is stable from frame to frame.

`--leaflet-method graph` keeps the original `LeafletFinder` behaviour, but it
is not a safe default. On seven DOTAP / PBD–PEO vesicles of ~2000 lipids,
measured over 30 sampled frames each, a cutoff of 10 Å separated the two
leaflets in 37–90 % of frames depending on the system; in the remaining frames
it returned all ~4080 GL1/GL2 anchors as a single group and a two-atom
remainder as the other leaflet. A cutoff of 12 Å merged the leaflets in nearly
every frame and 8 Å broke each leaflet into hundreds of fragments, so no
cutoff worked. A degenerate leaflet of that kind either crashes the Poisson
reconstruction or, when it survives, yields a surface cut through the whole
membrane and defect areas that are too large. The code now raises an ordinary
exception when a leaflet holds fewer than 100 anchors, so such a frame is
reported and skipped rather than taking the worker down.

**`fit_defects.py`** fits π from the exported area lists: a histogram in 1 Å²
bins, ordinary least squares of ln(pmf) on area over a chosen window, and
π = −1/slope.

## Versions in this repository

`CG2TS_v6.py` is the current version and the one this README describes.
`CG2TS_v5_polymer.py` and `CG2TS_v4.py` are kept for reproducing earlier
results; v5 contains the first copolymer bead lists, which were never reached
because the copolymer did not enter the leaflet selection, and it uses the
head-group radius for PEO.

## Install

```bash
pip install -r requirements.txt
```

## Use

A pure lipid bilayer, headless:

```bash
python CG2TS_v6.py --tpr md.tpr --xtc md.xtc --savedir ./results --no-gui
```

A lipid bilayer with a PBD–PEO diblock, parallel over eight processes. Here the
hydrophilic block is `PG1…PG20`, the junction bead is `B10`, and the two
deepest hydrophobic beads of each chain are `B1` and `S1`:

```bash
python CG2TS_v6.py --tpr md.tpr --xtc md.xtc --savedir ./results --no-gui \
    --workers 8 --leaflet-method z \
    --peo-names "PG1 PG2 PG3 PG4 PG5 PG6 PG7 PG8 PG9 PG10 PG11 PG12 PG13 PG14 PG15 PG16 PG17 PG18 PG19 PG20" \
    --junction-names "B10" \
    --pol-tail-sel "name B1 or name S1"
```

For a triblock the hydrophilic block sits at both ends, so there are two
junction beads and the deepest beads are in the middle of the chain:

```bash
    --junction-names "B1 B10" --pol-tail-sel "name B5 or name S5"
```

Omitting `--junction-names` runs the lipid-only analysis, in which the
copolymer is absent from the surface. Running a system both ways separates two
different questions: how defective the lipid matrix is, and how exposed the
hybrid surface is.

Then fit the decay constant:

```bash
python fit_defects.py ./results --fit-min 20 --fit-max 90
```

## Notes

- `--pol-tail-sel` must select **exactly two** beads per chain; they define the
  chain's hydrophobic direction.
- `--leaflet-cutoff` applies only to `--leaflet-method graph`; its default is
  15.0 Å. Check the reported leaflet populations before trusting a graph run:
  a vesicle usually needs `--leaflet-method radial` instead, since no cutoff
  separates its leaflets in every frame.
- Tail beads are looked up by residue name, from a table covering `DPPC`,
  `DPPG`, `CHOL` and `DTAP2`. Another lipid needs an entry added to the
  `seltail` dictionaries; without one the run stops with a `KeyError`.
- π depends on the fit window. Report the window alongside the value, and use
  the same one when comparing systems.

### Qt errors on some Linux systems

If the GUI fails with a Qt platform plugin or XDG session error:

```bash
export QT_QPA_PLATFORM=xcb
export XDG_SESSION_TYPE=x11
```

## Acknowledgements

This project is based on the original **CG2TS** methodology and implementation
developed by G. J. Agur Sevink and co-workers.

If you use this software in scientific work, please cite:

> van der Pol, R. W. I.; Brinkmann, B. W.; Sevink, G. J. A. Analyzing Lipid
> Membrane Defects via a Coarse-Grained to Triangulated Surface Map: The Role
> of Lipid Order and Local Curvature in Molecular Binding. *Journal of Chemical
> Theory and Computation* **2024**, *20*, 2888–2900.
> doi:[10.1021/acs.jctc.4c00082](https://doi.org/10.1021/acs.jctc.4c00082)

Original implementation:
<https://github.com/Asevink/Codes/blob/main/CG2TS.ipynb>

Modifications in this repository include code restructuring into a standalone
application, command-line and GUI support, parallel execution, the leaflet
assignment described above, copolymer support, and force-field-derived bead
radii.

## Contact

h.camoglu@outlook.com
