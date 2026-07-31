"""
Build a QM-ready embedded active-site cluster for AADH from 2AGY.

Target reaction: proton transfer from the tryptamine Schiff-base carbon
(TSH.CA) to Asp128-beta carboxylate oxygen (OD2), the rate-limiting
tunnelling step -- Masgrau et al., Science 312, 237 (2006).

Pipeline:
  1. select whole residues within R_cut of the D-A midpoint
  2. cap severed backbone bonds with hydrogen
  3. fill valences with hydrogens by VSEPR from heavy-atom geometry
  4. assign the total charge from residue formal charges
  5. relax ONLY the added hydrogens with GFN2-xTB, heavy atoms frozen at
     crystal positions (this is the embedded-cluster boundary condition
     validated in sigma_cluster_convergence.py)

Nothing here touches the experimental KIE. The cluster radius is set by the
convergence criterion from da_collective_mode_prescreen.py, not by the answer.

Run:
    python -m pcet_engine.benchmarks.aadh_cluster
"""

import os
import urllib.request

import numpy as np
from scipy.optimize import minimize

from pcet_engine.core.constants import ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM

CACHE = os.environ.get("PCET_PDB_CACHE", "/tmp/pcet_pdb")
PDB_ID = "2AGY"
CHAIN = "D"
DONOR = ("TSH", "CA")
ACCEPTOR = ("ASP", "OD2", "128")

# covalent radii (angstrom) for bond perception
COV = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05}
XH = {"C": 1.09, "N": 1.01, "O": 0.97, "S": 1.34}

# sigma-bond count (heavy neighbours + hydrogens) per atom of the standard
# residues. Name-based, because geometric hybridisation perception is
# unreliable at crystallographic resolution and these values are known.
BACKBONE = {"N": 3, "CA": 4, "C": 3, "O": 1, "OXT": 1}
SIDECHAIN = {
    "ALA": {"CB": 4},
    "ARG": {"CB": 4, "CG": 4, "CD": 4, "NE": 3, "CZ": 3, "NH1": 3, "NH2": 3},
    "ASN": {"CB": 4, "CG": 3, "OD1": 1, "ND2": 3},
    "ASP": {"CB": 4, "CG": 3, "OD1": 1, "OD2": 1},          # deprotonated
    "CYS": {"CB": 4, "SG": 2},
    "GLN": {"CB": 4, "CG": 4, "CD": 3, "OE1": 1, "NE2": 3},
    "GLU": {"CB": 4, "CG": 4, "CD": 3, "OE1": 1, "OE2": 1},  # deprotonated
    "GLY": {},
    "HIS": {"CB": 4, "CG": 3, "ND1": 3, "CD2": 3, "CE1": 3, "NE2": 2},  # neutral
    "ILE": {"CB": 4, "CG1": 4, "CG2": 4, "CD1": 4},
    "LEU": {"CB": 4, "CG": 4, "CD1": 4, "CD2": 4},
    "LYS": {"CB": 4, "CG": 4, "CD": 4, "CE": 4, "NZ": 4},    # protonated
    "MET": {"CB": 4, "CG": 4, "SD": 2, "CE": 4},
    "PHE": {"CB": 4, "CG": 3, "CD1": 3, "CD2": 3, "CE1": 3, "CE2": 3, "CZ": 3},
    "PRO": {"CB": 4, "CG": 4, "CD": 4},
    "SER": {"CB": 4, "OG": 2},
    "THR": {"CB": 4, "OG1": 2, "CG2": 4},
    "TRP": {"CB": 4, "CG": 3, "CD1": 3, "CD2": 3, "NE1": 3, "CE2": 3,
            "CE3": 3, "CZ2": 3, "CZ3": 3, "CH2": 3},
    "TYR": {"CB": 4, "CG": 3, "CD1": 3, "CD2": 3, "CE1": 3, "CE2": 3,
            "CZ": 3, "OH": 2},
    "VAL": {"CB": 4, "CG1": 4, "CG2": 4},
}
SIDECHAIN["PRO"]["N"] = 3   # no amide H

# The two non-standard residues, assigned from the chemistry rather than geometry.
# TSH = tryptamine Schiff base: N=CA is the imine, CA carries the transferring
# proton, CB is the sp3 methylene, the rest is the indole.
# TRQ = tryptophylquinone: a modified Trp; O7 is a quinone carbonyl oxygen.
LIGAND = {
    "TSH": {"N": 2, "CA": 3, "CB": 4, "CG": 3, "CD1": 3, "NE1": 3, "CD2": 3,
            "CE2": 3, "CE3": 3, "CZ2": 3, "CZ3": 3, "CH2": 3},
    "TRQ": {"N": 3, "CA": 4, "C": 3, "O": 1, "CB": 4, "CG": 3, "CD1": 3,
            "NE1": 3, "CD2": 3, "CE2": 3, "CE3": 3, "CZ2": 3, "CZ3": 3,
            "CH2": 3, "O7": 1},
}


def sigma_valence(a: "Atom") -> int | None:
    """Total sigma-bond count for a heavy atom, or None if unknown."""
    if a.resn in LIGAND:
        return LIGAND[a.resn].get(a.name)
    if a.resn in SIDECHAIN:
        if a.name in SIDECHAIN[a.resn]:
            return SIDECHAIN[a.resn][a.name]
        if a.name == "CA" and a.resn == "GLY":
            return 4
        return BACKBONE.get(a.name)
    return None

# formal charges of standard residues at pH 7
RES_CHARGE = {"ASP": -1, "GLU": -1, "LYS": 1, "ARG": 1}


class Atom:
    __slots__ = ("name", "resn", "resi", "chain", "elem", "xyz", "is_cap", "added_h")

    def __init__(self, name, resn, resi, chain, elem, xyz):
        self.name, self.resn, self.resi, self.chain = name, resn, resi, chain
        self.elem, self.xyz = elem, np.array(xyz)
        self.is_cap = False
        self.added_h = False


def fetch(pdb_id: str) -> str:
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{pdb_id}.pdb")
    if not os.path.exists(path):
        urllib.request.urlretrieve(
            f"https://files.rcsb.org/download/{pdb_id}.pdb", path)
    return path


def load_atoms(path: str, chain: str) -> list[Atom]:
    out = []
    for line in open(path):
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        if line[21] != chain:
            continue
        resn = line[17:20].strip()
        if resn == "HOH":
            continue
        if line[16] not in (" ", "A"):
            continue
        elem = (line[76:78].strip() or line[12:16].strip()[0]).capitalize()
        if elem == "H":
            continue
        out.append(Atom(line[12:16].strip(), resn, line[22:26].strip(), chain,
                        elem, [float(line[30:38]), float(line[38:46]),
                               float(line[46:54])]))
    return out


def bonded(a: Atom, b: Atom, tol: float = 0.45) -> bool:
    d = float(np.linalg.norm(a.xyz - b.xyz))
    return d < COV.get(a.elem, 0.8) + COV.get(b.elem, 0.8) + tol and d > 0.4


def select_cluster(atoms: list[Atom], donor: Atom, acceptor: Atom,
                   r_cut: float) -> list[Atom]:
    """Whole residues with any heavy atom inside r_cut of the D-A midpoint."""
    mid = 0.5 * (donor.xyz + acceptor.xyz)
    keys = set()
    for a in atoms:
        if np.linalg.norm(a.xyz - mid) <= r_cut:
            keys.add((a.chain, a.resn, a.resi))
    return [a for a in atoms if (a.chain, a.resn, a.resi) in keys], keys


def cap_and_protonate(cluster: list[Atom], all_atoms: list[Atom]):
    """Cap severed bonds and fill valences with hydrogens."""
    in_cluster = {id(a) for a in cluster}
    new_h: list[Atom] = []
    unknown: list[str] = []

    # neighbour lists within the whole structure (so we can see severed bonds)
    # spatial hash for speed
    grid: dict[tuple, list[Atom]] = {}
    for a in all_atoms:
        grid.setdefault(tuple((a.xyz // 3.0).astype(int)), []).append(a)

    def neighbours(a: Atom) -> list[Atom]:
        k = (a.xyz // 3.0).astype(int)
        cand = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    cand += grid.get((k[0] + dx, k[1] + dy, k[2] + dz), [])
        return [b for b in cand if b is not a and bonded(a, b)]

    for a in cluster:
        nb = neighbours(a)
        kept = [b for b in nb if id(b) in in_cluster]
        severed = [b for b in nb if id(b) not in in_cluster]

        # 1. cap each severed bond with H along the original bond vector
        for b in severed:
            u = b.xyz - a.xyz
            u /= np.linalg.norm(u)
            h = Atom("H", a.resn, a.resi, a.chain, "H",
                     a.xyz + u * XH.get(a.elem, 1.09))
            h.is_cap = True
            new_h.append(h)

        # 2. fill the remaining sigma valence with hydrogens
        target = sigma_valence(a)
        if target is None:
            unknown.append(f"{a.resn}{a.resi}.{a.name}")
            continue
        # severed neighbours were just capped with H, so they still occupy a slot
        n_add = target - len(nb)
        if n_add <= 0:
            continue
        dirs = [(b.xyz - a.xyz) / np.linalg.norm(b.xyz - a.xyz) for b in nb]
        sp2 = target == 3 and a.elem == "C"
        for u in _vsepr(dirs, n_add, sp2):
            h = Atom("H", a.resn, a.resi, a.chain, "H",
                     a.xyz + u * XH.get(a.elem, 1.09))
            h.added_h = True
            new_h.append(h)

    if unknown:
        raise ValueError("no valence rule for: " + ", ".join(sorted(set(unknown))))
    return new_h


def _perp(v: np.ndarray) -> np.ndarray:
    """Any unit vector perpendicular to v."""
    t = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(v, t))) > 0.9:
        t = np.array([0.0, 1.0, 0.0])
    u = np.cross(v, t)
    return u / np.linalg.norm(u)


def _vsepr(dirs: list[np.ndarray], n_add: int, sp2: bool) -> list[np.ndarray]:
    """Unit directions for n_add hydrogens given the existing bond directions.

    Built explicitly per case -- iteratively "point away from the sum" is
    degenerate whenever the existing bonds cancel, which silently stacks
    hydrogens on top of each other.
    """
    n = len(dirs)
    TET = np.deg2rad(109.47)

    if n == 3 and n_add == 1:                       # tetrahedral 4th
        s = np.sum(dirs, axis=0)
        return [-s / np.linalg.norm(s)]

    if n == 2 and n_add == 1:                       # sp2 third / sp3 with 1 H
        s = np.sum(dirs, axis=0)
        return [-s / np.linalg.norm(s)]

    if n == 2 and n_add == 2:                       # sp3 CH2
        b = -np.sum(dirs, axis=0)
        nb = np.linalg.norm(b)
        b = b / nb if nb > 1e-6 else _perp(dirs[0])
        ax = np.cross(dirs[0], dirs[1])
        na = np.linalg.norm(ax)
        ax = ax / na if na > 1e-6 else _perp(b)
        half = TET / 2.0
        return [b * np.cos(half) + ax * np.sin(half),
                b * np.cos(half) - ax * np.sin(half)]

    if n == 1 and n_add == 1:                       # e.g. hydroxyl / thiol
        ax = _perp(dirs[0])
        ang = np.pi - TET
        return [-dirs[0] * np.cos(ang) + ax * np.sin(ang)]

    if n == 1 and n_add == 2:                       # sp2 =CH2 / NH2
        ax = _perp(dirs[0])
        ang = np.deg2rad(120.0)
        base = -dirs[0]
        perp2 = np.cross(dirs[0], ax)
        perp2 /= np.linalg.norm(perp2)
        return [base * np.cos(np.pi - ang) + ax * np.sin(np.pi - ang),
                base * np.cos(np.pi - ang) - ax * np.sin(np.pi - ang)]

    if n == 1 and n_add == 3:                       # methyl
        z = -dirs[0]
        x = _perp(z)
        y = np.cross(z, x)
        out = []
        for k in range(3):
            phi = 2.0 * np.pi * k / 3.0
            out.append(z * np.cos(np.pi - TET)
                       + (x * np.cos(phi) + y * np.sin(phi)) * np.sin(np.pi - TET))
        return out

    # fallback: spread on a cone away from the existing bonds
    s = np.sum(dirs, axis=0) if dirs else np.array([0.0, 0.0, 1.0])
    ns = np.linalg.norm(s)
    z = -s / ns if ns > 1e-6 else np.array([0.0, 0.0, 1.0])
    x = _perp(z)
    y = np.cross(z, x)
    return [z * 0.5 + (x * np.cos(2 * np.pi * k / n_add)
                       + y * np.sin(2 * np.pi * k / n_add)) * 0.866
            for k in range(n_add)]


def total_charge(keys) -> int:
    q = 0
    for _chain, resn, _resi in keys:
        q += RES_CHARGE.get(resn, 0)
    return q


def write_xyz(path: str, atoms, comment: str = "") -> None:
    with open(path, "w") as fh:
        fh.write(f"{len(atoms)}\n{comment}\n")
        for a in atoms:
            fh.write(f"{a.elem:<2s} {a.xyz[0]:12.6f} {a.xyz[1]:12.6f} "
                     f"{a.xyz[2]:12.6f}\n")


def relax_hydrogens(atoms, charge: int, movable: np.ndarray, maxiter: int = 600):
    """Relax only the flagged atoms (the added H) with GFN2-xTB."""
    from tblite.interface import Calculator

    Z = {"H": 1, "C": 6, "N": 7, "O": 8, "S": 16}
    numbers = np.array([Z[a.elem] for a in atoms])
    pos = np.array([a.xyz for a in atoms]) * ANGSTROM_TO_BOHR
    idx = np.where(movable)[0]

    def eg(x):
        p = pos.copy()
        p[idx] = x.reshape(-1, 3)
        calc = Calculator("GFN2-xTB", numbers, p, charge=float(charge))
        calc.set("verbosity", 0)
        calc.set("max-iter", 300)
        res = calc.singlepoint()
        g = np.array(res.get("gradient"))[idx]
        return float(res.get("energy")), g.ravel()

    r = minimize(eg, pos[idx].ravel(), jac=True, method="L-BFGS-B",
                 options={"maxiter": maxiter, "gtol": 1e-5})
    pos[idx] = r.x.reshape(-1, 3)
    for a, p in zip(atoms, pos):
        a.xyz = p * BOHR_TO_ANGSTROM
    return float(r.fun), float(np.max(np.abs(r.jac)))


def build(r_cut: float = 6.0, outdir: str = "/tmp/aadh_cluster"):
    os.makedirs(outdir, exist_ok=True)
    atoms = load_atoms(fetch(PDB_ID), CHAIN)

    donor = next(a for a in atoms if a.resn == DONOR[0] and a.name == DONOR[1])
    acceptor = next(a for a in atoms if a.resn == ACCEPTOR[0]
                    and a.name == ACCEPTOR[1] and a.resi == ACCEPTOR[2])
    d_DA = float(np.linalg.norm(acceptor.xyz - donor.xyz))

    cluster, keys = select_cluster(atoms, donor, acceptor, r_cut)
    print(f"AADH cluster from {PDB_ID} chain {CHAIN}, R_cut = {r_cut} A")
    print(f"  D-A: {DONOR[0]}.{DONOR[1]} -> {ACCEPTOR[0]}{ACCEPTOR[2]}.{ACCEPTOR[1]}"
          f" = {d_DA:.2f} A")
    print(f"  residues ({len(keys)}): "
          + ", ".join(sorted(f"{r}{i}" for _c, r, i in keys)))
    print(f"  heavy atoms: {len(cluster)}")

    new_h = cap_and_protonate(cluster, atoms)
    full = cluster + new_h
    q = total_charge(keys)
    n_cap = sum(1 for h in new_h if h.is_cap)
    print(f"  hydrogens added: {len(new_h)} ({n_cap} caps, "
          f"{len(new_h) - n_cap} valence-fill)")
    print(f"  total atoms: {len(full)}, formal charge: {q:+d}")

    write_xyz(os.path.join(outdir, "cluster_raw.xyz"), full, "before H relaxation")

    movable = np.array([False] * len(cluster) + [True] * len(new_h))
    print("  relaxing hydrogens (heavy atoms frozen) ...")
    e, gmax = relax_hydrogens(full, q, movable)
    print(f"  E = {e:.6f} Eh, max|grad on H| = {gmax:.2e}")
    write_xyz(os.path.join(outdir, "cluster_hrelaxed.xyz"), full,
              f"AADH R_cut={r_cut} charge={q}")

    # sanity: no H sitting on top of anything
    P = np.array([a.xyz for a in full])
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
    np.fill_diagonal(D, 9e9)
    print(f"  closest contact after relaxation: {D.min():.3f} A")
    return full, q, cluster, new_h, donor, acceptor


if __name__ == "__main__":
    build()
