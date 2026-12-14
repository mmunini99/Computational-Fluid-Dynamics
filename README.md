# OpenFOAM cavity and Poiseuille flow: profiles of U, V, p

Requirements: OpenFOAM, Python 3, `numpy, scipy, pandas`, ParaView


In `system/controlDict` set `writeFormat ascii;` and `writeCompression off;`.

## 1. Lid Driven Cavity

Re = 1/nu (lid velocity = 1, size = 1), set `nu` in `constant/transportProperties`.

Inside the folder (of a given simulation), run the following:

```bash
blockMesh
checkMesh
icoFoam                 # or: pimpleFoam
```

For `pimpleFoam` add `constant/momentumTransport` with `simulationType laminar;`.

## 1.a. Streamfunction

Inside the folder, run the following:

```bash
postProcess -func streamFunction -latestTime
```

## 1.b. Centerlines of U, V, p (cavity)

```bash
postProcess -func writeCellCentres -latestTime   # writes the C field
python3.11 get_profile_u_and_v.py folder_name
```

Output: `folder_name/centerlines_t<time>.csv`
(Ux on x = 0.5 and Uy on y = 0.5, to compare with Ghia et al.).

Options: `--time 30` to choose the time, no argument = all `name*/` folders.

## 2. Poiseuille flow (channel)

Channel between two walls at y = 0 and y = H, flow along x.
Boundary conditions: inlet `U fixedValue`, `p zeroGradient`;
outlet `p fixedValue 0`, `U zeroGradient`; top and bottom `noSlip`.

```bash
blockMesh
checkMesh
icoFoam                 # or: pimpleFoam
```

```bash
python get_info_from_foam.py <case>  
```

If no -t args, then taken the last time frame.

Output: `<case>/profile_new_midx_t5.txt` with columns `y Ux p`, and `dpdx` in the header.

The script takes the profile `Ux(y)` at mid-x, where the flow is fully developed,
and fits `dp/dx` from the pressure field between 20% and 80% of the channel length
(change it with `--fit-range 0.3 0.7`). The value is also printed on screen.

Output: `poiseuille/profile_new_midx_t5.txt` with columns `y Ux p`.


## Grid note

OpenFOAM stores U and p at the **cell centres**, from `h/2` to `1 - h/2`
(h = 1/N), not on the walls. The scripts add the wall values by hand
(cavity script only; `get_info_from_foam.py` gives cell-centre values only,
so the first and last points are at `h/2` from the walls).
In `get_profile_u_and_v.py` the sampling starts at 0.005, so the mesh needs
at least ~100 cells per side. For coarser meshes use:

```python
s = np.linspace(C[:, :2].min() + 1e-9, C[:, :2].max() - 1e-9, 400)
```

Use an odd N (e.g. 129) so that x = 0.5 falls exactly on cell centres.

## Jupyter Notebook for Validation

There are 2 notebooks for the analysis with the benchmark of Ghia et al. for the Lid Driven Cavity and with the analytical solution for the Poiseuille Flow.
