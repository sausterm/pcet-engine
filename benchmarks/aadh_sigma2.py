"""
AADH sigma, take 2: cached, diagnosable, and a convergence series from one Hessian.

Take 1 (aadh_sigma.py) returned sigma = 0.496 A against a literature ~0.11 A,
and printed the reason on the line above: one imaginary mode. The compliance
identity sigma^2 = kT s^T H^-1 s is only defined at a genuine minimum -- H^-1
weights each mode by 1/lambda, so a single near-zero or negative eigenvalue can
swamp the sum. Same standard applied to excised water clusters in
sigma_cluster_convergence.py: not at a minimum => compliance undefined.

Three changes:

  1. CACHE. Relaxed geometry and Hessian go to disk, so diagnosis and re-analysis
     cost nothing. Take 1 threw away 70 minutes of compute.
  2. ATOM-BASED free region, not whole residues. Whole surface residues of a
     truncated cluster dangle into vacuum and are far floppier than they are in
     the protein; if any couples to the D-A axis it inflates the compliance.
     Selecting free atoms by distance keeps the free region compact and buried.
  3. DIAGNOSTICS. Mode-resolved decomposition c = sum_k (s.v_k)^2 / lambda_k,
     so it is visible which modes carry the compliance, what the imaginary mode
     looks like along the D-A axis, and whether dropping it is legitimate or is
     hiding the answer.

One Hessian over the largest free region gives the whole convergence series by
sub-blocking (a geometry that is a constrained minimum for the large free set is
stationary for any subset).

Run:
    python -m pcet_engine.benchmarks.aadh_sigma2
"""

import os
import time

import numpy as np
from scipy.optimize import minimize

from pcet_engine.benchmarks.aadh_cluster import build
from pcet_engine.benchmarks.aadh_sigma import xtb_eg, Z
from pcet_engine.core.constants import (
    ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM, KB_HARTREE,
)

T = 298.15
CACHE = "/tmp/aadh_cluster"


def relax(atoms, charge, free_mask, tag, gtol=1e-4, maxiter=600):
    """Relax the free atoms. Progress is printed and geometry checkpointed --
    a silent multi-hour optimisation with no intermediate state is not
    debuggable, which is how the first two attempts were wasted."""
    path = os.path.join(CACHE, f"relaxed_{tag}.npz")
    if os.path.exists(path):
        d = np.load(path)
        for a, p in zip(atoms, d["xyz"]):
            a.xyz = p
        print(f"  [cached] relaxed geometry, E = {float(d['E']):.6f} Eh")
        return float(d["E"])

    numbers = np.array([Z[a.elem] for a in atoms])
    pos = np.array([a.xyz for a in atoms]) * ANGSTROM_TO_BOHR
    idx = np.where(free_mask)[0]
    state = {"n": 0, "t0": time.time(), "last": None}

    def fun(x):
        p = pos.copy()
        p[idx] = x.reshape(-1, 3)
        e, g = xtb_eg(numbers, p, charge)
        state["n"] += 1
        state["last"] = (e, float(np.max(np.abs(g[idx]))))
        return e, g[idx].ravel()

    def cb(xk):
        e, gm = state["last"]
        el = time.time() - state["t0"]
        print(f"    iter ~{state['n']:4d}  E = {e:.6f}  max|g| = {gm:.2e}  "
              f"[{el:.0f}s, {el / max(state['n'],1):.2f}s/call]", flush=True)
        p = pos.copy()
        p[idx] = xk.reshape(-1, 3)
        np.savez(path + ".ckpt.npz", xyz=p * BOHR_TO_ANGSTROM)

    t0 = time.time()
    r = minimize(fun, pos[idx].ravel(), jac=True, method="L-BFGS-B", callback=cb,
                 options={"maxiter": maxiter, "gtol": gtol, "ftol": 1e-12})
    pos[idx] = r.x.reshape(-1, 3)
    for a, p in zip(atoms, pos):
        a.xyz = p * BOHR_TO_ANGSTROM
    print(f"  relaxed in {time.time() - t0:.0f}s ({state['n']} calls): "
          f"E = {r.fun:.6f} Eh, max|grad| = {np.max(np.abs(r.jac)):.2e}")
    np.savez(path, xyz=np.array([a.xyz for a in atoms]), E=r.fun)
    return float(r.fun)


def hessian(atoms, charge, free_idx, tag, h=0.005):
    path = os.path.join(CACHE, f"hessian_{tag}.npz")
    if os.path.exists(path):
        d = np.load(path)
        print(f"  [cached] Hessian {d['H'].shape}")
        return d["H"]

    numbers = np.array([Z[a.elem] for a in atoms])
    pos = np.array([a.xyz for a in atoms]) * ANGSTROM_TO_BOHR
    dof = np.concatenate([[3 * i, 3 * i + 1, 3 * i + 2] for i in free_idx])
    n = len(dof)
    H = np.zeros((n, n))
    flat = pos.ravel()
    t0 = time.time()
    t_last = [time.time()]
    for k, d_ in enumerate(dof):
        for sgn in (+1, -1):
            x = flat.copy()
            x[d_] += sgn * h
            _, g = xtb_eg(numbers, x.reshape(-1, 3), charge)
            H[k] += sgn * g.ravel()[dof] / (2 * h)
        if k % 30 == 0:
            print(f"    hessian col {k}/{n}  [{time.time() - t0:.0f}s]", flush=True)
    H = 0.5 * (H + H.T)
    print(f"  Hessian ({n} DOF) in {time.time() - t0:.0f}s")
    np.savez(path, H=H)
    return H


def b_vector(free_idx, atoms, donor, acceptor):
    ia = next(k for k, a in enumerate(atoms) if a is acceptor)
    idn = next(k for k, a in enumerate(atoms) if a is donor)
    e = acceptor.xyz - donor.xyz
    e = e / np.linalg.norm(e)
    loc = {a: k for k, a in enumerate(free_idx)}
    s = np.zeros(3 * len(free_idx))
    s[3 * loc[ia]:3 * loc[ia] + 3] = e
    s[3 * loc[idn]:3 * loc[idn] + 3] = -e
    return s


def analyse(H, s, label, lam_floor=None, verbose=False):
    """Mode-resolved compliance. Returns (sigma_A, n_neg, table)."""
    w, V = np.linalg.eigh(H)
    proj = V.T @ s
    n_neg = int(np.sum(w < -1e-8))

    keep = np.ones_like(w, dtype=bool)
    if lam_floor is not None:
        keep = w > lam_floor
    contrib = np.zeros_like(w)
    contrib[keep] = proj[keep] ** 2 / w[keep]
    c = float(contrib.sum())
    sigma = float(np.sqrt(max(KB_HARTREE * T * c, 0.0))) * BOHR_TO_ANGSTROM

    if verbose:
        order = np.argsort(-np.abs(contrib))[:8]
        print(f"    {'lambda':>12} {'(s.v)^2':>10} {'contrib':>12} {'% of c':>8}")
        for k in order:
            print(f"    {w[k]:>12.6f} {proj[k]**2:>10.4f} {contrib[k]:>12.3f} "
                  f"{100 * contrib[k] / c if c else 0:>7.1f}%")
    return sigma, n_neg, c, w, proj


def main(r_cut=6.0, free_radius=5.0):
    os.makedirs(CACHE, exist_ok=True)
    atoms, charge, heavy, added_h, donor, acceptor = build(r_cut=r_cut)
    mid = 0.5 * (donor.xyz + acceptor.xyz)

    # atom-based free region: compact and buried, unlike whole-residue selection
    dist = np.array([np.linalg.norm(a.xyz - mid) for a in atoms])
    free_mask = dist <= free_radius
    # the donor and acceptor must be free
    for a in (donor, acceptor):
        free_mask[next(k for k, x in enumerate(atoms) if x is a)] = True
    print(f"\nfree region: atoms within {free_radius} A of the D-A midpoint")
    print(f"  free atoms {int(free_mask.sum())} of {len(atoms)} "
          f"(frozen buffer {len(atoms) - int(free_mask.sum())})")

    tag = f"rc{r_cut:g}_fr{free_radius:g}"
    relax(atoms, charge, free_mask, tag)
    d_DA = float(np.linalg.norm(acceptor.xyz - donor.xyz))
    print(f"  D-A after relaxation: {d_DA:.3f} A "
          f"(crystal 3.60, benchmark literature 3.05)")

    free_idx = np.where(free_mask)[0]
    H = hessian(atoms, charge, free_idx, tag)
    s = b_vector(free_idx, atoms, donor, acceptor)

    print(f"\n=== full free region ({len(free_idx)} atoms) ===")
    sigma, n_neg, c, w, proj = analyse(H, s, "full", verbose=True)
    print(f"  imaginary modes: {n_neg}   compliance {c:.3f}   sigma {sigma:.4f} A")

    if n_neg:
        print(f"\n  imaginary-mode diagnosis:")
        for k in np.where(w < -1e-8)[0]:
            print(f"    lambda = {w[k]:+.6f}, (s.v)^2 = {proj[k]**2:.5f}, "
                  f"contributes {100 * (proj[k]**2 / w[k]) / c:.1f}% of c")

    print("\n  sigma with soft modes removed (floor on lambda):")
    for floor in (0.0, 1e-4, 1e-3, 3e-3, 1e-2):
        sg, _, cc, _, _ = analyse(H, s, "floor", lam_floor=floor)
        print(f"    lambda > {floor:<8.0e}  ->  sigma = {sg:.4f} A  (c = {cc:.2f})")

    # convergence series by sub-blocking the same Hessian
    print("\n  free-region convergence (sub-blocks of the same Hessian):")
    print(f"    {'R_free':>7} {'atoms':>6} {'imag':>5} {'sigma (A)':>10}")
    for rf in (3.0, 3.5, 4.0, 4.5, 5.0, 5.5, free_radius):
        sub = [k for k, i in enumerate(free_idx) if dist[i] <= rf]
        for a in (donor, acceptor):
            ia = next(k for k, x in enumerate(atoms) if x is a)
            j = int(np.where(free_idx == ia)[0][0])
            if j not in sub:
                sub.append(j)
        sub = sorted(set(sub))
        if len(sub) < 4:
            continue
        dsub = np.concatenate([[3 * k, 3 * k + 1, 3 * k + 2] for k in sub])
        Hs = H[np.ix_(dsub, dsub)]
        ss = s[dsub]
        sg, nn, cc, _, _ = analyse(Hs, ss)
        print(f"    {rf:>7.1f} {len(sub):>6d} {nn:>5d} {sg:>10.4f}")

    print("\n  literature (never used as input): benchmark 0.112 A (est., N/C pair)")
    return sigma


if __name__ == "__main__":
    main()
