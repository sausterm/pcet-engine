"""
Compute the proton potential -- and hence delta_0 -- for AADH from the embedded
cluster. No fitting to the experimental KIE.

The vibronic rate wants the proton potential along the transfer coordinate at a
FIXED donor-acceptor distance R. That is a rigid scan of the transferring
hydrogen along the TSH.CA ... ASP128.OD2 axis, everything else held at the
relaxed cluster geometry.

From the resulting V(r):
  - the two wells give delta_0 = r_product_min - r_reactant_min
  - the reactant well curvature gives omega_H

Both of these are parameters the benchmark currently supplies by hand or fits by
bisection. Here they fall out of the scan, so neither ever appears as a fitted
number -- and once the potential itself is handed to
PCETRateEngine.compute_rate_from_potential, they do not appear at all.

CAVEAT: GFN2-xTB proton-transfer potentials are qualitative. The barrier and the
product well depth in particular would want DFT before any number here is
treated as final.

Run:
    python -m pcet_engine.benchmarks.aadh_delta0
"""

import numpy as np

from pcet_engine.benchmarks.aadh_cluster import build
from pcet_engine.benchmarks.aadh_sigma import relax_subset, xtb_eg, Z
from pcet_engine.core.constants import (
    ANGSTROM_TO_BOHR, HARTREE_TO_KCALMOL, HARTREE_TO_EV,
)


def find_transferring_h(atoms, donor, acceptor):
    """The hydrogen on the donor carbon that points toward the acceptor."""
    best, best_score = None, -1e9
    e = acceptor.xyz - donor.xyz
    e = e / np.linalg.norm(e)
    for a in atoms:
        if a.elem != "H":
            continue
        d = np.linalg.norm(a.xyz - donor.xyz)
        if d > 1.3:
            continue
        score = float(np.dot((a.xyz - donor.xyz) / d, e))
        if score > best_score:
            best, best_score = a, score
    return best, best_score


def scan(atoms, charge, donor, acceptor, h_atom, n_points=41,
         pad_lo=0.85, pad_hi=0.95):
    """Rigid scan of the proton along the D-A axis. Returns (r_ang, V_eV)."""
    numbers = np.array([Z[a.elem] for a in atoms])
    base = np.array([a.xyz for a in atoms])
    ih = next(k for k, a in enumerate(atoms) if a is h_atom)

    d_vec = acceptor.xyz - donor.xyz
    R = float(np.linalg.norm(d_vec))
    e = d_vec / R

    # sample from just off the donor to just off the acceptor
    r_vals = np.linspace(pad_lo, R - pad_hi, n_points)
    energies = []
    for r in r_vals:
        pos = base.copy()
        pos[ih] = donor.xyz + e * r
        E, _ = xtb_eg(numbers, pos * ANGSTROM_TO_BOHR, charge)
        energies.append(E)
    V = np.array(energies)
    return r_vals, (V - V.min()) * HARTREE_TO_EV, R


def analyse(r, V_eV):
    """Locate the wells, then delta_0 and the reactant frequency."""
    from pcet_engine.core.constants import (
        AMU_TO_AU, HARTREE_TO_CM, PROTON_MASS_AMU, EV_TO_HARTREE, BOHR_TO_ANGSTROM,
    )
    # local minima
    mins = [i for i in range(1, len(V_eV) - 1)
            if V_eV[i] <= V_eV[i - 1] and V_eV[i] <= V_eV[i + 1]]
    if len(mins) < 2:
        return None, None, mins

    # reactant = the minimum nearest the donor, product = nearest the acceptor
    i_R, i_P = mins[0], mins[-1]
    delta_0 = float(r[i_P] - r[i_R])

    # omega_H from a parabolic fit around the reactant minimum
    lo, hi = max(i_R - 3, 0), min(i_R + 4, len(r))
    c = np.polyfit(r[lo:hi], V_eV[lo:hi], 2)
    k_eV_per_A2 = 2.0 * c[0]
    k_au = k_eV_per_A2 * EV_TO_HARTREE * BOHR_TO_ANGSTROM ** 2
    m = PROTON_MASS_AMU * AMU_TO_AU
    omega_cm = float(np.sqrt(max(k_au, 0.0) / m)) * HARTREE_TO_CM
    return delta_0, omega_cm, (i_R, i_P, mins)


def main(r_cut=6.0, free_radius=5.0, n_points=41):
    atoms, charge, heavy, added_h, donor, acceptor = build(r_cut=r_cut)
    mid = 0.5 * (donor.xyz + acceptor.xyz)
    keys_free = {(a.chain, a.resn, a.resi) for a in heavy
                 if np.linalg.norm(a.xyz - mid) <= free_radius}
    free_mask = np.array([(a.chain, a.resn, a.resi) in keys_free for a in atoms])
    print("\nrelaxing free region before the scan ...")
    e, gmax = relax_subset(atoms, charge, free_mask)
    print(f"  E = {e:.6f} Eh, max|grad| = {gmax:.2e}")

    h_atom, align = find_transferring_h(atoms, donor, acceptor)
    print(f"  transferring H found, alignment with D-A axis = {align:.2f}")

    r, V, R = scan(atoms, charge, donor, acceptor, h_atom, n_points)
    print(f"  scanned {n_points} points, R(D-A) = {R:.3f} A")

    print(f"\n  {'r (A)':>8} {'V (eV)':>9}   (r measured from the donor carbon)")
    for i in range(0, len(r), max(1, len(r) // 20)):
        print(f"  {r[i]:>8.3f} {V[i]:>9.4f}")

    delta_0, omega_cm, info = analyse(r, V)
    if delta_0 is None:
        print("\n  SINGLE WELL — no proton-transfer double well at this geometry.")
        print("  (mins found:", info, ")")
    else:
        i_R, i_P, mins = info
        print(f"\n  wells at r = {r[i_R]:.3f} and {r[i_P]:.3f} A")
        print(f"  barrier from reactant = {max(V[i_R:i_P]) - V[i_R]:.3f} eV")
        print(f"\n  DELTA_0 = {delta_0:.3f} A")
        print(f"  OMEGA_H = {omega_cm:.0f} cm^-1")
        print("\n  literature comparison (not used as input):")
        print("    benchmark table delta_0 (Cat. II, SHS tabulation): 0.465 A")
        print("    Masgrau Science 2006 tunnelling distance:          ~0.6 A")
        print("    benchmark omega_H:                                 3000 cm^-1")
    np.save("/tmp/aadh_cluster/scan_r.npy", r)
    np.save("/tmp/aadh_cluster/scan_V_eV.npy", V)
    print("\n  saved scan to /tmp/aadh_cluster/scan_{r,V_eV}.npy")
    return r, V


if __name__ == "__main__":
    main()
