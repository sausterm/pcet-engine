"""
Open-data cross-implementation validation.

Runs the pcet_engine FGH rate pipeline on PUBLISHED proton potentials from the
Hammes-Schiffer group's pyPCET package (github.com/shsgroup/pyPCET, GPLv3) and
compares against pyPCET's own reference rate. No KIE is fit anywhere: the proton
potentials and gating distribution are taken verbatim from the published data,
so agreement is an independent test that our implementation of the SHS/Soudackov
formalism is correct.

This is a *reproduction* (implementation validation), NOT a blind KIE prediction:
the pyPCET example computes k_H for the RNR Y356-Y731 tyrosine-tyrosine PCET step,
for which there is no cleanly measured experimental KIE.

DATA / LICENSE
    pyPCET is GPLv3. Its data is NOT redistributed in this repo. To run this
    validation, clone pyPCET and point PYPCET_DIR at it (or stage the example
    data under data/external/pyPCET/). The script skips cleanly if absent.

        git clone https://github.com/shsgroup/pyPCET /tmp/pyPCET
        PYPCET_DIR=/tmp/pyPCET python benchmarks/pypcet_open_validation.py

Reference (pyPCET example2, Zhong et al. JACS 2025, 147, 4459):
    k_H (R-averaged) = 1.5788e3 s^-1
"""

import os
import sys
import numpy as np

from pcet_engine.core.rate_engine import PCETRateEngine

# --- locate the published proton-potential data (not committed) ---
_CANDIDATES = [
    os.environ.get("PYPCET_DIR", ""),
    os.path.join(os.path.dirname(__file__), "..", "data", "external", "pyPCET"),
    "/tmp/pyPCET",
]


def _find_rnr_dir():
    for base in _CANDIDATES:
        if not base:
            continue
        for sub in ("examples/example2_Y356-Y731", "example2_Y356-Y731"):
            d = os.path.join(base, sub)
            if os.path.isdir(os.path.join(d, "proton_potentials")):
                return d
    return None


# thermodynamic parameters (Zhong et al. JACS 2025; PCET between two tyrosines)
KCAL2EV = 0.0433641
DELTA_G_KCAL = 0.0
LAMBDA_KCAL = 18.86
V_EL_KCAL = 0.8
TEMP = 298.0
REFERENCE_KH = 1.5788e3  # pyPCET example2 R-averaged k_H (s^-1)


def run(verbose=True):
    rnr = _find_rnr_dir()
    if rnr is None:
        print("[skip] pyPCET RNR data not found. Set PYPCET_DIR or stage under "
              "data/external/pyPCET/. See module docstring.")
        return None

    Rs = np.arange(2.42, 3.2, 0.1)
    engine = PCETRateEngine(temperature=TEMP, n_reactant_states=7,
                            n_product_states=7)

    kH = np.zeros(len(Rs))
    kD = np.zeros(len(Rs))
    for i, R in enumerate(Rs):
        f = os.path.join(rnr, "proton_potentials", f"R{R:.2f}_potential.dat")
        rp, E_reac, E_prod = np.loadtxt(f, usecols=(0, 1, 2), unpack=True)
        # data are in kcal/mol; engine expects eV potential arrays
        res = engine.compute_rate_from_potential(
            r_grid=rp,
            V_reactant=E_reac * KCAL2EV,
            V_product=E_prod * KCAL2EV,
            V_el=V_EL_KCAL,
            delta_G=DELTA_G_KCAL,
            lambda_reorg=LAMBDA_KCAL,
        )
        kH[i], kD[i] = res.k_H, res.k_D

    # R-average with the umbrella-sampled gating distribution p(R)
    prf = os.path.join(rnr, "p_R_umbrella_A.dat")
    R_pr, p_R = np.loadtxt(prf, usecols=(0, 1), unpack=True)
    trapz = getattr(np, "trapz", None) or np.trapezoid
    w = np.interp(Rs, R_pr, p_R, left=0.0, right=0.0)
    w = w / trapz(w, Rs)
    kH_avg = trapz(kH * w, Rs)
    kD_avg = trapz(kD * w, Rs)
    kie = kH_avg / kD_avg if kD_avg > 0 else float("inf")
    ratio = kH_avg / REFERENCE_KH

    if verbose:
        print("Open-data validation: RNR Y356-Y731 (pyPCET proton potentials)")
        print(f"  <k_H> = {kH_avg:.3e} s^-1   (pyPCET ref {REFERENCE_KH:.3e}; "
              f"ratio {ratio:.2f})")
        print(f"  <k_D> = {kD_avg:.3e} s^-1")
        print(f"  KIE   = {kie:.1f}  (no experimental KIE for this step; "
              f"reproduction only)")
        verdict = "PASS" if 0.5 < ratio < 2.0 else "CHECK"
        print(f"  implementation cross-check vs pyPCET: {verdict} "
              f"(within 2x of reference)")

    return {"k_H": kH_avg, "k_D": kD_avg, "KIE": kie, "ratio_vs_pypcet": ratio}


if __name__ == "__main__":
    out = run()
    sys.exit(0 if out is None or 0.5 < out["ratio_vs_pypcet"] < 2.0 else 1)
