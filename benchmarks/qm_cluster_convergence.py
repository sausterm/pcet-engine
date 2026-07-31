"""
Cluster-size convergence of the donor-acceptor compliance in REAL quantum chemistry.

Companion to sigma_cluster_convergence.py, which answered the same question on an
anisotropic network model (uniform springs). The ANM result was that a frozen
(mechanically embedded) boundary converges within a few percent by ~5-8 A, while
an excised free cluster is several-fold too soft out to ~16 A. The obvious
objection is that uniform springs are not real chemistry.

Here the same scan is run with GFN2-xTB on a hydrogen-bonded water cluster: a
central O-H...O donor-acceptor pair embedded in a growing shell of explicit
waters. Real electronic structure, real hydrogen bonds, heterogeneous force
constants, full anharmonic PES sampled at a genuine minimum.

Protocol (mirrors QM/MM practice):
  1. Build and fully optimise the reference cluster once -> equilibrium geometry.
  2. For each cluster radius R_cut, at that fixed geometry:
       frozen -- atoms outside R_cut held fixed; take the Hessian block for the
                 inner atoms. This is an embedded cluster.
       free   -- excise the inner atoms and treat them in isolation.
  3. Compliance of the D-A distance, sigma^2 = kT * s^T H^+ s.

What this does and does not establish: it tests whether the ANM conclusion
survives real chemistry at the scale of a solvation shell. It is NOT an enzyme,
and it does not probe protein-scale collective (hinge/loop) modes. See
sigma_cluster_convergence.py part D for that.

Run:
    python -m pcet_engine.benchmarks.qm_cluster_convergence
"""

import time

import numpy as np
from scipy.optimize import minimize

from pcet_engine.core.constants import (
    ANGSTROM_TO_BOHR,
    BOHR_TO_ANGSTROM,
    HARTREE_TO_CM,
    KB_HARTREE,
    AMU_TO_AU,
)

T = 298.15
RNG = np.random.default_rng(20260730)

O, H = 8, 1
MASS = {8: 15.995, 1: 1.008}


# =====================================================================
# geometry
# =====================================================================

def build_water_cluster(n_waters: int, spacing: float = 2.85) -> tuple[np.ndarray, np.ndarray]:
    """Compact water cluster: O on an FCC lattice, random rigid-body orientations."""
    a = spacing * np.sqrt(2.0)
    reps = int(np.ceil((n_waters / 4.0) ** (1.0 / 3.0))) + 2
    basis = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]) * a
    pts = []
    for i in range(-reps, reps + 1):
        for j in range(-reps, reps + 1):
            for k in range(-reps, reps + 1):
                for b in basis:
                    pts.append(np.array([i, j, k]) * a + b)
    pts = np.array(pts)
    keep = np.argsort(np.linalg.norm(pts, axis=1))[:n_waters]
    o_pos = pts[keep] - pts[keep].mean(axis=0)

    # rigid monomer, angstrom
    r_OH, ang = 0.958, np.deg2rad(104.5)
    mono = np.array([
        [0.0, 0.0, 0.0],
        [r_OH, 0.0, 0.0],
        [r_OH * np.cos(ang), r_OH * np.sin(ang), 0.0],
    ])

    nums, pos = [], []
    for c in o_pos:
        q = RNG.normal(size=4)
        q /= np.linalg.norm(q)
        w, x, y, z = q
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        frag = mono @ R.T + c
        nums += [O, H, H]
        pos.append(frag)
    return np.array(nums), np.vstack(pos)


# =====================================================================
# xTB driver
# =====================================================================

class XTB:
    def __init__(self, numbers: np.ndarray):
        self.numbers = numbers
        self._calls = 0

    def eg(self, pos_bohr: np.ndarray) -> tuple[float, np.ndarray]:
        from tblite.interface import Calculator
        calc = Calculator("GFN2-xTB", self.numbers, pos_bohr)
        calc.set("verbosity", 0)
        calc.set("max-iter", 250)
        res = calc.singlepoint()
        self._calls += 1
        return float(res.get("energy")), np.array(res.get("gradient"))


def optimize(
    numbers: np.ndarray,
    pos_ang: np.ndarray,
    gmax_target: float = 2e-5,
    max_rounds: int = 8,
) -> np.ndarray:
    """L-BFGS relaxation on the GFN2-xTB surface, restarted until tight.

    The compliance is only defined at a genuine minimum, so the reference
    geometry must have no imaginary modes. L-BFGS-B stalls well short of that
    from a lattice guess, hence the restarts.
    """
    drv = XTB(numbers)
    x = (pos_ang * ANGSTROM_TO_BOHR).ravel()

    def fun(v):
        e, g = drv.eg(v.reshape(-1, 3))
        return e, g.ravel()

    for _ in range(max_rounds):
        res = minimize(fun, x, jac=True, method="L-BFGS-B",
                       options={"maxiter": 4000, "gtol": 1e-10, "ftol": 1e-16})
        x = res.x
        gmax = np.max(np.abs(res.jac))
        if gmax < gmax_target:
            break
    return x.reshape(-1, 3) * BOHR_TO_ANGSTROM


def numerical_hessian(numbers: np.ndarray, pos_ang: np.ndarray, h: float = 0.005) -> np.ndarray:
    """Central-difference Cartesian Hessian in hartree/bohr^2 from xTB gradients."""
    drv = XTB(numbers)
    x = (pos_ang * ANGSTROM_TO_BOHR).ravel()
    n = x.size
    Hm = np.zeros((n, n))
    for i in range(n):
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        _, gp = drv.eg(xp.reshape(-1, 3))
        _, gm = drv.eg(xm.reshape(-1, 3))
        Hm[i] = (gp.ravel() - gm.ravel()) / (2 * h)
    return 0.5 * (Hm + Hm.T)


# =====================================================================
# compliance
# =====================================================================

def b_vector(n_atoms: int, d: int, a: int, e: np.ndarray) -> np.ndarray:
    s = np.zeros(3 * n_atoms)
    s[3 * a:3 * a + 3] = e
    s[3 * d:3 * d + 3] = -e
    return s


def compliance(Hm: np.ndarray, s: np.ndarray, free: bool) -> tuple[float, int]:
    """Returns (s^T H^+ s, n_negative_eigenvalues)."""
    w = np.linalg.eigvalsh(Hm)
    n_neg = int(np.sum(w < -1e-6))
    if free:
        return float(s @ np.linalg.pinv(Hm, rcond=1e-7) @ s), n_neg
    return float(s @ np.linalg.solve(Hm, s)), n_neg


def sigma_from_compliance(c: float) -> float:
    return float(np.sqrt(max(KB_HARTREE * T * c, 0.0))) * BOHR_TO_ANGSTROM


# =====================================================================
# main scan
# =====================================================================

def run(n_waters: int = 45) -> None:
    print("=" * 78)
    print(f"GFN2-xTB cluster convergence, {n_waters} waters ({3 * n_waters} atoms)")
    print("=" * 78)

    t0 = time.time()
    numbers, pos = build_water_cluster(n_waters)
    print(f"built; optimising {3 * n_waters} atoms on the GFN2-xTB surface ...")
    pos = optimize(numbers, pos)
    print(f"optimised in {time.time() - t0:.0f}s")

    # donor/acceptor = the H-bonded O...O pair closest to the centroid
    o_idx = np.where(numbers == O)[0]
    centroid = pos[o_idx].mean(axis=0)
    best, pair = 1e9, None
    for i in range(len(o_idx)):
        for j in range(i + 1, len(o_idx)):
            a, b = o_idx[i], o_idx[j]
            d = np.linalg.norm(pos[a] - pos[b])
            if not (2.5 < d < 3.2):
                continue
            score = np.linalg.norm(0.5 * (pos[a] + pos[b]) - centroid)
            if score < best:
                best, pair = score, (int(a), int(b))
    donor, acceptor = pair
    r = pos[acceptor] - pos[donor]
    d_DA = float(np.linalg.norm(r))
    e_DA = r / d_DA
    midpoint = 0.5 * (pos[donor] + pos[acceptor])
    print(f"D-A pair: atoms {donor}/{acceptor}, O...O = {d_DA:.3f} A\n")

    print("computing reference Hessian (whole cluster) ...")
    t0 = time.time()
    H_full = numerical_hessian(numbers, pos)
    print(f"done in {time.time() - t0:.0f}s")

    s_full = b_vector(len(numbers), donor, acceptor, e_DA)
    c_ref, n_neg_ref = compliance(H_full, s_full, free=True)
    print(f"reference compliance {c_ref:.5f} -> sigma = "
          f"{sigma_from_compliance(c_ref):.4f} A   (imaginary modes: {n_neg_ref})\n")

    # whole-molecule shells: include a water only if its O is inside R_cut
    o_of_atom = np.repeat(np.arange(n_waters), 3)
    d_o_mid = np.linalg.norm(pos[numbers == O] - midpoint, axis=1)

    print(f"{'R_cut (A)':>10} {'waters':>7} {'atoms':>6} {'frozen/ref':>11} "
          f"{'free/ref':>9} {'sig bracket':>12} {'imag(free)':>11}")
    print("-" * 78)

    for R_cut in (3.5, 4.5, 5.5, 6.5, 7.5, 9.0):
        mols = np.where(d_o_mid <= R_cut)[0]
        keep = np.where(np.isin(o_of_atom, mols))[0]
        if donor not in keep or acceptor not in keep or len(keep) == len(numbers):
            continue

        dof = np.concatenate([[3 * i, 3 * i + 1, 3 * i + 2] for i in keep])
        local = {a: k for k, a in enumerate(keep)}
        s_sub = b_vector(len(keep), local[donor], local[acceptor], e_DA)

        c_fr, _ = compliance(H_full[np.ix_(dof, dof)], s_sub, free=False)
        H_ex = numerical_hessian(numbers[keep], pos[keep])
        c_fe, n_neg = compliance(H_ex, s_sub, free=True)

        brack = np.sqrt(abs(c_fe / c_fr)) if c_fr > 0 else float("nan")
        print(f"{R_cut:>10.1f} {len(mols):>7d} {len(keep):>6d} {c_fr / c_ref:>11.3f} "
              f"{c_fe / c_ref:>9.3f} {brack:>11.2f}x {n_neg:>11d}")

    print("-" * 78)
    print("frozen = embedded cluster (outer atoms fixed); free = excised in isolation.")
    print("'imag(free)' counts negative Hessian eigenvalues: an excised cluster is")
    print("not even at a minimum of its own surface.")
    print()


if __name__ == "__main__":
    run()
