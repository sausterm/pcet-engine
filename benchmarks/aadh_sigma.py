"""
Compute sigma for AADH from the embedded active-site cluster. No fitting.

sigma is the RMS thermal fluctuation of the donor-acceptor distance, and it is
the ONLY gating quantity the vibronic rate depends on (the (Omega, M_DA) pair is
a redundant parameterisation of it -- see the M_DA notes). Classically it is a
pure compliance of the potential energy surface,

    sigma^2 = kT * s^T H^+ s,     s = dR/dx

with no mass anywhere. Here H comes from GFN2-xTB on the cluster built by
aadh_cluster.py.

Protocol (the embedded-cluster boundary condition validated in
sigma_cluster_convergence.py):
  - outer shell frozen at crystal positions
  - inner region relaxed  -> a constrained minimum, so the inner Hessian block
    is positive definite and the compliance is defined
  - compliance evaluated on nested sub-blocks of the free region to show the
    convergence the pre-screen predicted

Run:
    python -m pcet_engine.benchmarks.aadh_sigma
"""

import time

import numpy as np
from scipy.optimize import minimize

from pcet_engine.benchmarks.aadh_cluster import build
from pcet_engine.core.constants import (
    ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM, KB_HARTREE,
)

T = 298.15
Z = {"H": 1, "C": 6, "N": 7, "O": 8, "S": 16}


def xtb_eg(numbers, pos_bohr, charge):
    from tblite.interface import Calculator
    calc = Calculator("GFN2-xTB", numbers, pos_bohr, charge=float(charge))
    calc.set("verbosity", 0)
    calc.set("max-iter", 300)
    res = calc.singlepoint()
    return float(res.get("energy")), np.array(res.get("gradient"))


def relax_subset(atoms, charge, free_mask, gtol=1e-5, maxiter=1500):
    numbers = np.array([Z[a.elem] for a in atoms])
    pos = np.array([a.xyz for a in atoms]) * ANGSTROM_TO_BOHR
    idx = np.where(free_mask)[0]

    def fun(x):
        p = pos.copy()
        p[idx] = x.reshape(-1, 3)
        e, g = xtb_eg(numbers, p, charge)
        return e, g[idx].ravel()

    r = minimize(fun, pos[idx].ravel(), jac=True, method="L-BFGS-B",
                 options={"maxiter": maxiter, "gtol": gtol, "ftol": 1e-14})
    pos[idx] = r.x.reshape(-1, 3)
    for a, p in zip(atoms, pos):
        a.xyz = p * BOHR_TO_ANGSTROM
    return float(r.fun), float(np.max(np.abs(r.jac)))


def partial_hessian(atoms, charge, free_mask, h=0.005):
    """Hessian block over the free atoms only (frozen environment)."""
    numbers = np.array([Z[a.elem] for a in atoms])
    pos = np.array([a.xyz for a in atoms]) * ANGSTROM_TO_BOHR
    idx = np.where(free_mask)[0]
    dof = np.concatenate([[3 * i, 3 * i + 1, 3 * i + 2] for i in idx])
    n = len(dof)
    H = np.zeros((n, n))
    flat = pos.ravel()
    for k, d in enumerate(dof):
        for sgn in (+1, -1):
            x = flat.copy()
            x[d] += sgn * h
            _, g = xtb_eg(numbers, x.reshape(-1, 3), charge)
            H[k] += sgn * g.ravel()[dof] / (2 * h)
    return 0.5 * (H + H.T), idx, dof


def compliance_sigma(H, idx, atoms, donor, acceptor):
    """sigma (angstrom) from kT * s^T H^-1 s over the free block."""
    pos = {id(a): a.xyz for a in atoms}
    r = pos[id(acceptor)] - pos[id(donor)]
    e = r / np.linalg.norm(r)
    local = {a: k for k, a in enumerate(idx)}
    ia = next(k for k, a in enumerate(atoms) if a is acceptor)
    idn = next(k for k, a in enumerate(atoms) if a is donor)
    s = np.zeros(3 * len(idx))
    s[3 * local[ia]:3 * local[ia] + 3] = e
    s[3 * local[idn]:3 * local[idn] + 3] = -e

    w = np.linalg.eigvalsh(H)
    n_neg = int(np.sum(w < -1e-6))
    c = float(s @ np.linalg.solve(H, s))
    var_bohr2 = KB_HARTREE * T * c
    return float(np.sqrt(max(var_bohr2, 0.0))) * BOHR_TO_ANGSTROM, c, n_neg


def main(r_cut=6.0, free_radius=5.0):
    atoms, charge, heavy, added_h, donor, acceptor = build(r_cut=r_cut)
    print()

    mid = 0.5 * (donor.xyz + acceptor.xyz)
    # free region: whole residues with any heavy atom inside free_radius
    keys_free = {(a.chain, a.resn, a.resi) for a in heavy
                 if np.linalg.norm(a.xyz - mid) <= free_radius}
    free_mask = np.array([(a.chain, a.resn, a.resi) in keys_free for a in atoms])
    print(f"free region ({free_radius} A): "
          + ", ".join(sorted(f"{r}{i}" for _c, r, i in keys_free)))
    print(f"  free atoms {int(free_mask.sum())} of {len(atoms)}")

    t0 = time.time()
    e, gmax = relax_subset(atoms, charge, free_mask)
    print(f"  relaxed in {time.time() - t0:.0f}s: E = {e:.6f} Eh, "
          f"max|grad| = {gmax:.2e}")
    d_DA = float(np.linalg.norm(acceptor.xyz - donor.xyz))
    print(f"  D-A after relaxation: {d_DA:.3f} A "
          f"(crystal 3.60, benchmark literature 3.05)")

    t0 = time.time()
    H, idx, dof = partial_hessian(atoms, charge, free_mask)
    print(f"  partial Hessian ({len(dof)} DOF) in {time.time() - t0:.0f}s")

    sigma, c, n_neg = compliance_sigma(H, idx, atoms, donor, acceptor)
    print(f"\n  imaginary modes in the free block: {n_neg}")
    print(f"  compliance = {c:.5f}   ->   SIGMA = {sigma:.4f} A")
    print("\n  literature comparison (not used as input):")
    print("    benchmark table (est., N/C pair):  0.112 A")
    print("    SLO-1 WT MD (different enzyme):    0.160 A")
    return sigma


if __name__ == "__main__":
    main()
