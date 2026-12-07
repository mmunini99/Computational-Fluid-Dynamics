#!/usr/bin/env python3
import argparse, glob, os, re, sys
import numpy as np

U_LID = 1.0

def latest_time(case, wanted=None):
    times = []
    for d in os.listdir(case):
        try: times.append((float(d), d))
        except ValueError: pass
    if not times: sys.exit(f"{case}: nessuna cartella tempo")
    times.sort()
    if wanted is None: return times[-1][1]
    best = min(times, key=lambda t: abs(t[0] - float(wanted)))
    return best[1]

def read_internal(path, ncomp):
    txt = open(path).read()
    m = re.search(r'internalField\s+nonuniform\s+List<\w+>\s*(\d+)\s*\(', txt)
    if m:
        n = int(m.group(1))
        end = txt.index('\n)', m.end())
        block = txt[m.end():end].replace('(', ' ').replace(')', ' ')
        a = np.array(block.split(), dtype=float)
        return a.reshape(n, ncomp) if ncomp > 1 else a
    m = re.search(r'internalField\s+uniform\s+([^;]+);', txt)
    if m:
        v = np.array(m.group(1).replace('(', ' ').replace(')', ' ').split(), dtype=float)
        return v
    sys.exit(f"{path}: internalField non leggibile (writeFormat ascii?)")

def extract(case, wanted_time=None):
    t = latest_time(case, wanted_time)
    U = read_internal(os.path.join(case, t, "U"), 3)
    p = read_internal(os.path.join(case, t, "p"), 1)
    n = U.shape[0]
    N = int(round(np.sqrt(n)))
    if N * N != n: sys.exit(f"{case}: {n} celle, non N x N")
    # blockMesh: indice cella = i + N*j  (x veloce)  ->  campo[j, i]
    Ux = U[:, 0].reshape(N, N)
    Uy = U[:, 1].reshape(N, N)
    P  = p.reshape(N, N)
    c  = (np.arange(N) + 0.5) / N                 # centri cella (uniforme, L=1)
    h  = N // 2
    # x=0.5 cade sulla faccia fra colonne h-1 e h (N pari): media delle due
    ux_v = 0.5 * (Ux[:, h-1] + Ux[:, h]); uy_v = 0.5 * (Uy[:, h-1] + Uy[:, h]); p_v = 0.5 * (P[:, h-1] + P[:, h])
    uy_h = 0.5 * (Uy[h-1, :] + Uy[h, :]); ux_h = 0.5 * (Ux[h-1, :] + Ux[h, :]); p_h = 0.5 * (P[h-1, :] + P[h, :])
    if N % 2:   # N dispari: x=0.5 e' un centro cella
        ux_v, uy_v, p_v = Ux[:, h], Uy[:, h], P[:, h]
        uy_h, ux_h, p_h = Uy[h, :], Ux[h, :], P[h, :]
    # punti di parete (condizioni al contorno): u=0 su fondo, u=U_LID sul lid; v=0 su tutte
    y  = np.concatenate([[0.0], c, [1.0]])
    x  = y.copy()
    ux_v = np.concatenate([[0.0], ux_v, [U_LID]]); uy_v = np.concatenate([[0.0], uy_v, [0.0]])
    p_v  = np.concatenate([[p_v[0]], p_v, [p_v[-1]]])                  # zeroGradient
    uy_h = np.concatenate([[0.0], uy_h, [0.0]]);   ux_h = np.concatenate([[0.0], ux_h, [0.0]])
    p_h  = np.concatenate([[p_h[0]], p_h, [p_h[-1]]])
    return t, (y, ux_v, uy_v, p_v), (x, ux_h, uy_h, p_h)

def save_csv(case, t, vert, horiz):
    out = os.path.join(case, f"centerlines_t{t}.csv")
    with open(out, "w") as f:
        f.write("# vertical x=0.5: y, Ux, Uy, p | horizontal y=0.5: x, Ux, Uy, p\n")
        f.write("y,Ux_vert,Uy_vert,p_vert,x,Ux_horiz,Uy_horiz,p_horiz\n")
        for a, b in zip(zip(*vert), zip(*horiz)):
            f.write(",".join(f"{v:.8e}" for v in (*a, *b)) + "\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="*")
    ap.add_argument("--time", default=None)
    a = ap.parse_args()
    cases = a.cases or sorted(glob.glob("cavity_Re*/"))
    for c in cases:
        t, v, h = extract(c, a.time)
        print(save_csv(c, t, v, h), end="")
