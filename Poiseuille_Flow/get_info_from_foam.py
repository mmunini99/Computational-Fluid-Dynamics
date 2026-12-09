#!/usr/bin/env python3

import argparse
import gzip
import os
import re
import numpy as np

NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"


def read_text(path):
    if os.path.exists(path):
        with open(path) as f:
            return f.read()
    if os.path.exists(path + ".gz"):
        with gzip.open(path + ".gz", "rt") as f:
            return f.read()
    raise FileNotFoundError(path)


def clean_foam(text, path=""):
    if re.search(r"format\s+binary", text):
        raise ValueError(f"{path} is binary; set 'writeFormat ascii;' in controlDict "
                         "(and re-run / use foamFormatConvert).")
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"FoamFile\s*\{.*?\}", "", text, flags=re.S)
    return text


def find_time_dir(case, t):
    for d in os.listdir(case):
        try:
            if abs(float(d) - float(t)) < 1e-9 and os.path.isdir(os.path.join(case, d)):
                return d
        except ValueError:
            continue
    raise FileNotFoundError(f"No time directory for t={t} in {case}")


def read_internal_field(path):
    """Read internalField of an ASCII OpenFOAM volScalarField / volVectorField."""
    text = clean_foam(read_text(path), path)

    m = re.search(r"internalField\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\(", text)
    if m:
        kind, n = m.group(1), int(m.group(2))
        body = text[m.end():]
        body = body[:re.search(r"^\)\s*;", body, re.M).start()]
        vals = np.array(re.findall(NUM, body), dtype=float)
        return vals.reshape(n, 3) if kind == "vector" else vals

    m = re.search(r"internalField\s+uniform\s+([^;]+);", text)
    if m:
        return np.array(re.findall(NUM, m.group(1)), dtype=float)

    raise ValueError(f"Could not parse internalField in {path}")


def list_body(text):
    """Return the text after the 'N (' that opens the main list of a polyMesh file."""
    m = re.search(r"(\d+)\s*\(", text)
    return text[m.end():]


def cell_centres_from_mesh(case):
    mesh = os.path.join(case, "constant", "polyMesh")

    pts_txt = clean_foam(read_text(os.path.join(mesh, "points")), "points")
    pts = np.array(re.findall(NUM, list_body(pts_txt)), dtype=float).reshape(-1, 3)

    faces_txt = clean_foam(read_text(os.path.join(mesh, "faces")), "faces")
    faces = [np.array(f.split(), dtype=int)
             for _, f in re.findall(r"(\d+)\s*\(([^)]*)\)", list_body(faces_txt))]

    own = np.array(re.findall(r"\d+", list_body(clean_foam(read_text(os.path.join(mesh, "owner")), "owner"))), dtype=np.int64)
    nei = np.array(re.findall(r"\d+", list_body(clean_foam(read_text(os.path.join(mesh, "neighbour")), "neighbour"))), dtype=np.int64)

    if len(faces) != len(own):
        raise ValueError(f"Parsed {len(faces)} faces but {len(own)} owners")

    ncells = own.max() + 1
    npts = len(pts)
    cell_ids, pt_ids = [], []
    for fi, f in enumerate(faces):
        cell_ids.append(np.full(len(f), own[fi]))
        pt_ids.append(f)
        if fi < len(nei):
            cell_ids.append(np.full(len(f), nei[fi]))
            pt_ids.append(f)
    cell_ids = np.concatenate(cell_ids)
    pt_ids = np.concatenate(pt_ids)

    # unique (cell, point) pairs -> average of the cell's vertices
    key = np.unique(cell_ids * npts + pt_ids)
    c, p = key // npts, key % npts
    count = np.bincount(c, minlength=ncells)
    centres = np.zeros((ncells, 3))
    for d in range(3):
        centres[:, d] = np.bincount(c, weights=pts[p, d], minlength=ncells) / count
    return centres


def read_pressure(case, tdir, ncells):
    """Read p at the given time; return None (with a warning) if not available."""
    try:
        p = read_internal_field(os.path.join(case, tdir, "p"))
    except FileNotFoundError:
        print(f"WARNING: {tdir}/p not found, pressure will not be written.")
        return None
    if p.size == 1:                       # uniform field
        p = np.full(ncells, p[0])
    if len(p) != ncells:
        raise ValueError(f"p has {len(p)} cells but mesh has {ncells}")
    return p


def dpdx_from_pressure(x, p, frac=(0.2, 0.8)):
    """
    Pressure gradient dp/dx from the whole p field: p is averaged over all
    cells with the same x (i.e. over y and z), then a straight line is fitted
    for x in [x0 + frac[0]*L, x0 + frac[1]*L], skipping inlet/outlet regions.
    Returns (dpdx, p_at_x_columns, x_columns).
    """
    xr = np.round(x, 9)
    x_cols, inv = np.unique(xr, return_inverse=True)
    p_cols = np.bincount(inv, weights=p) / np.bincount(inv)
    L = x_cols.max() - x_cols.min()
    sel = (x_cols >= x_cols.min() + frac[0] * L) & (x_cols <= x_cols.min() + frac[1] * L)
    if sel.sum() < 2:
        sel[:] = True
    slope = np.polyfit(x_cols[sel], p_cols[sel], 1)[0]
    return slope, p_cols, x_cols


def main():
    ap = argparse.ArgumentParser(description="Ux and p profile at mid-x for all y cells")
    ap.add_argument("case", help="OpenFOAM case directory")
    ap.add_argument("--time", "-t", default="5", help="time to read (default: 5)")
    ap.add_argument("--out", "-o", default=None,
                    help="output txt (default: <case>/profile_midx_t<time>.txt)")
    ap.add_argument("--fit-range", nargs=2, type=float, default=(0.2, 0.8),
                    metavar=("F0", "F1"),
                    help="fraction of the domain length (in x) used to fit dp/dx "
                         "(default: 0.2 0.8)")
    args = ap.parse_args()

    case = os.path.abspath(args.case)
    tdir = find_time_dir(case, args.time)

    U = read_internal_field(os.path.join(case, tdir, "U"))
    C = cell_centres_from_mesh(case)
    if U.ndim == 1:                       # uniform field
        U = np.tile(U, (len(C), 1))
    if len(U) != len(C):
        raise ValueError(f"U has {len(U)} cells but mesh has {len(C)}")
    x, y, ux = C[:, 0], C[:, 1], U[:, 0]

    p = read_pressure(case, tdir, len(C))

    # column of cells closest to the middle of the domain in x
    x_mid = 0.5 * (x.min() + x.max())
    x_cols = np.unique(np.round(x, 9))
    x_sel = x_cols[np.argmin(np.abs(x_cols - x_mid))]
    mask = np.isclose(x, x_sel, atol=1e-8 * max(1.0, abs(x_sel)) + 1e-9)

    order = np.argsort(y[mask])
    y_p, ux_p = y[mask][order], ux[mask][order]

    out = args.out or os.path.join(case, f"profile_new_midx_t{tdir}.txt")
    header = (f"Ux profile at mid-x | case: {case} | time = {tdir} | "
              f"x_mid = {x_mid:.8g} | x used = {x_sel:.8g} | cells = {len(y_p)}")

    if p is None:
        header += f"\n{'y':>16s} {'Ux':>16s}"
        data = np.column_stack([y_p, ux_p])
        fmt = "%16.8e"
    else:
        dpdx, _, _ = dpdx_from_pressure(x, p, tuple(args.fit_range))
        p_p = p[mask][order]
        header = (header.replace("Ux profile", "Ux and p profile")
                  + f" | dpdx = {dpdx:.8e} (fit over x in "
                    f"[{args.fit_range[0]}, {args.fit_range[1]}] of the length)"
                  + f"\n{'y':>16s} {'Ux':>16s} {'p':>16s}")
        data = np.column_stack([y_p, ux_p, p_p])
        fmt = "%16.8e"
        print(f"dp/dx from the pressure field = {dpdx:.6g}")

    np.savetxt(out, data, fmt=fmt, header=header)
    print(f"Saved {len(y_p)} points (x = {x_sel:.6g}) to {out}")


if __name__ == "__main__":
    main()
