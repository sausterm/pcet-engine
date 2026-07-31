"""
Pre-screen: is the donor-acceptor distance of a given enzyme set by local
stiffness, or by a soft collective mode?

sigma_cluster_convergence.py part D found the failure mode of the embedded-cluster
route to sigma: when the D-A pair straddles a soft collective degree of freedom,
no local cluster captures the D-A fluctuation (still 41% low at 16 A). The
protein-scale test for that is cheap, so it should be run BEFORE committing to
an expensive QM/MM cluster calculation on any particular enzyme.

Method. Build an all-heavy-atom anisotropic network model from the crystal
structure, then measure the frozen-boundary compliance of the D-A coordinate
as a function of cluster radius:

    sigma^2 proportional to s^T H^-1 s,   s = dR/dx

If the curve flattens by ~10-12 A, the D-A distance is locally determined and a
QM/MM cluster of that size will capture sigma. If it keeps climbing out to 25 A+,
a global mode carries D-A character and MD is unavoidable for that system.

No quantum chemistry, no MD, seconds per enzyme.

Run:
    python -m pcet_engine.benchmarks.da_collective_mode_prescreen
"""

import os
import urllib.request

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

CACHE = os.environ.get("PCET_PDB_CACHE", "/tmp/pcet_pdb")

# (label, pdb id, donor (resname, atoms), acceptor (resname, atoms), note)
# Where several atoms match, the one nearest the donor is used -- PHM has two
# copper sites 11 A apart and only CuM is the acceptor.
SYSTEMS = [
    ("DHFR", "1RX2", ("NAP", ["C4N"]), ("FOL", ["C6"]),
     "hydride C->C, no metal; loop motion is the classic soft mode"),
    ("LADH", "1HLD", ("PFB", ["C7"]), ("NAD", ["C4N"]),
     "hydride C->C, Zn site; domain closure on cofactor binding"),
    ("PHM", "1OPM", ("IYG", ["CAT"]), ("CU", ["CU"]),
     "HAT C->Cu(M)/O2; two domains bridged by solvent"),
    # AADH: the proton acceptor is Asp128-beta, NOT the quinone oxygen
    # (Masgrau et al., Science 312, 237 (2006): transfer "predominantly to
    # oxygen O2 of Asp(128)beta", tunnelling over ~0.6 A). The donor is the
    # Schiff-base carbon TSH.CA -- connectivity in 2AGY confirms TSH.N is 1.34 A
    # from TSH.CA (the C=N) and 1.51 A from TRQ.CH2.
    ("AADH", "2AGY", ("TSH", ["CA"]), ("ASP", ["OD2"], "128"),
     "C-H cleavage to Asp128-beta carboxylate; heterotetramer"),
    # positive control: the SAME structure with the far copper (CuH, 11 A away)
    # substituted for the real acceptor. The D-A axis then spans two domains and
    # the screen should flag it. If this passes, the screen has no teeth.
    ("PHM [CONTROL: wrong Cu]", "1OPM", ("IYG", ["CAT"]), ("CU", ["CU"]),
     "deliberately mis-assigned to the distal copper", True),
]


def fetch(pdb_id: str) -> str:
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{pdb_id}.pdb")
    if not os.path.exists(path):
        urllib.request.urlretrieve(
            f"https://files.rcsb.org/download/{pdb_id}.pdb", path)
    return path


def parse_pdb(path: str):
    """All heavy atoms, every chain, protein + ligands, waters dropped.

    Every chain is kept: for AADH/MADH the folded unit is a heterotetramer, and
    an elastic network of one chain would misrepresent the environment.
    """
    coords, names, resn, resi = [], [], [], []
    for line in open(path):
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        rn = line[17:20].strip()
        if rn == "HOH":
            continue
        elem = line[76:78].strip() or line[12:16].strip()[0]
        if elem == "H":
            continue
        alt = line[16]
        if alt not in (" ", "A"):
            continue
        coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        names.append(line[12:16].strip())
        resn.append(rn)
        resi.append(line[22:26].strip())
    return np.array(coords), names, resn, resi


def matches(names, resn, resi, spec) -> list[int]:
    """spec = (resname, [atom names]) or (resname, [atom names], residue number)."""
    rn, ans = spec[0], spec[1]
    want_resi = spec[2] if len(spec) > 2 else None
    return [i for i, (n, r, ri) in enumerate(zip(names, resn, resi))
            if r == rn and n in ans and (want_resi is None or ri == want_resi)]


def pick_pair(coords, names, resn, resi, d_spec, a_spec, farthest: bool = False):
    """Donor = first match; acceptor = nearest (or farthest) matching atom."""
    d_hits = matches(names, resn, resi, d_spec)
    a_hits = matches(names, resn, resi, a_spec)
    if not d_hits:
        raise KeyError(f"donor {d_spec} not found")
    if not a_hits:
        raise KeyError(f"acceptor {a_spec} not found")
    donor = d_hits[0]
    dists = [float(np.linalg.norm(coords[j] - coords[donor])) for j in a_hits]
    j = int(np.argmax(dists) if farthest else np.argmin(dists))
    return donor, a_hits[j]


def anm_sparse(coords: np.ndarray, cutoff: float = 8.0) -> sp.csr_matrix:
    """All-heavy-atom ANM Hessian, sparse."""
    n = len(coords)
    tree = sp.csr_matrix((n, n))  # placeholder, use brute-force neighbour search
    rows, cols, vals = [], [], []

    # neighbour list via a uniform grid
    cell = cutoff
    grid: dict[tuple[int, int, int], list[int]] = {}
    keys = np.floor(coords / cell).astype(int)
    for i, k in enumerate(map(tuple, keys)):
        grid.setdefault(k, []).append(i)

    diag = np.zeros((n, 3, 3))
    for i in range(n):
        ki = tuple(keys[i])
        cand = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    cand += grid.get((ki[0] + dx, ki[1] + dy, ki[2] + dz), [])
        for j in cand:
            if j <= i:
                continue
            d_vec = coords[j] - coords[i]
            d = float(np.linalg.norm(d_vec))
            if d > cutoff or d < 1e-6:
                continue
            blk = np.outer(d_vec, d_vec) / (d * d)
            for a in range(3):
                for b in range(3):
                    rows += [3 * i + a, 3 * j + a]
                    cols += [3 * j + b, 3 * i + b]
                    vals += [-blk[a, b], -blk[a, b]]
            diag[i] += blk
            diag[j] += blk

    for i in range(n):
        for a in range(3):
            for b in range(3):
                rows.append(3 * i + a)
                cols.append(3 * i + b)
                vals.append(diag[i, a, b])

    return sp.csr_matrix((vals, (rows, cols)), shape=(3 * n, 3 * n))


def screen(label: str, pdb_id: str, d_spec, a_spec, note: str,
           farthest: bool = False) -> None:
    coords, names, resn, resi = parse_pdb(fetch(pdb_id))
    donor, acceptor = pick_pair(coords, names, resn, resi, d_spec, a_spec, farthest)

    r = coords[acceptor] - coords[donor]
    d_DA = float(np.linalg.norm(r))
    e = r / d_DA
    mid = 0.5 * (coords[donor] + coords[acceptor])

    H = anm_sparse(coords)
    d_mid = np.linalg.norm(coords - mid, axis=1)
    prot_radius = float(np.linalg.norm(coords - coords.mean(axis=0), axis=1).max())

    print(f"\n{label}  ({pdb_id}, {len(coords)} heavy atoms, "
          f"radius {prot_radius:.0f} A)")
    print(f"  D-A: {d_spec[0]}.{d_spec[1][0]} -> {a_spec[0]}.{names[acceptor]} "
          f"= {d_DA:.2f} A")
    print(f"  {note}")

    radii = [6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0]
    out = []
    for R_cut in radii:
        idx = np.where(d_mid <= R_cut)[0]
        if donor not in idx or acceptor not in idx:
            out.append((R_cut, 0, np.nan))
            continue
        if len(idx) > 0.95 * len(coords):   # need a real frozen boundary
            break
        dof = np.concatenate([[3 * i, 3 * i + 1, 3 * i + 2] for i in idx])
        local = {a: k for k, a in enumerate(idx)}
        s = np.zeros(3 * len(idx))
        s[3 * local[acceptor]:3 * local[acceptor] + 3] = e
        s[3 * local[donor]:3 * local[donor] + 3] = -e

        Hs = H[dof][:, dof].tocsc()
        y = spla.spsolve(Hs, s)
        out.append((R_cut, len(idx), float(s @ y)))

    ref = out[-1][2]
    print(f"  {'R_cut':>7} {'atoms':>7} {'compliance':>12} {'/ largest':>10}")
    for R_cut, n, c in out:
        frac = c / ref if np.isfinite(c) else np.nan
        print(f"  {R_cut:>7.0f} {n:>7d} {c:>12.5f} {frac:>10.3f}")

    # Verdict. Two conditions, both required:
    #   (i) a 12 A cluster recovers >=95% of the largest-cluster compliance, and
    #   (ii) the curve has stopped rising -- <1% gain over the last radius step.
    # Condition (ii) matters: a slow monotonic climb that has not terminated means
    # the true value is unknown and larger than anything measured, which an
    # absolute-ratio test alone will wave through.
    at12 = next((c for R, n, c in out if R == 12.0 and np.isfinite(c)), None)
    fin = [c for R, n, c in out if np.isfinite(c)]
    if at12 is None or len(fin) < 2:
        print("  VERDICT: inconclusive (cluster hit the protein boundary)")
        return
    ratio = at12 / ref
    last_step = (fin[-1] - fin[-2]) / ref
    if ratio >= 0.95 and last_step < 0.01:
        print(f"  VERDICT: LOCAL — 12 A recovers {ratio:.0%}; converged "
              f"(last step +{last_step:.1%}). Embedded-cluster route valid.")
    else:
        why = []
        if ratio < 0.95:
            why.append(f"12 A recovers only {ratio:.0%}")
        if last_step >= 0.01:
            why.append(f"still rising at the largest cluster (+{last_step:.1%})")
        print(f"  VERDICT: COLLECTIVE — {'; '.join(why)}. "
              f"Cluster route unsafe; needs MD.")


def main() -> None:
    print("=" * 78)
    print("D-A collective-mode pre-screen (all-heavy-atom ANM, cutoff 8 A)")
    print("=" * 78)
    print("Compliance rising with cluster radius = the D-A distance is controlled")
    print("by progressively larger-scale motion. Flat = locally determined.")
    for s in SYSTEMS:
        try:
            screen(*s)
        except Exception as exc:  # noqa: BLE001
            print(f"\n{s[0]} ({s[1]}): FAILED — {exc}")
    print()


if __name__ == "__main__":
    main()
