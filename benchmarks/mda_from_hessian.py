"""
Can the effective gating mass M_DA be determined from a Hessian?

Context: the corrected JPCB benchmark (paper/mda_bottleneck_subsection.tex)
identifies M_DA as "the dominant, least-constrained parameter" -- varying it
from 14 to 100 amu moves the SLO-1 KIE from 0.6 to 81 -- and recommends that
future QM/MM studies report it alongside the gating frequency Omega.

This script tests whether that recommendation is well-posed. It checks three
things:

  1. SUM RULE. Summed over normal modes, the D-A distance modulation obeys
     sum_k c_k^2 = G_RR = 1/m_D + 1/m_A exactly (Wilson G-matrix element).
     So 1/sum_k c_k^2 is the two-body reduced mass, always, for any molecule
     of any size. A *collective* effective mass of 100 amu cannot be a
     mechanical property of the D-A coordinate.

  2. SINGLE-MODE MASS. For one mode, M_DA = 1/c_k^2 >= mu_2body, and can be
     arbitrarily large when that mode carries only a small share of the D-A
     modulation. This is the only sense in which M_DA = 100 amu is meaningful:
     it says the promoting mode moves R by ~sqrt(mu/100) ~ 26% of what a free
     C...O oscillator would.

  3. REDUNDANCY. The vibronic rate depends on (Omega, M_DA) only through
     sigma^2 = kT/(M_DA Omega^2). The pair is therefore a two-parameter
     description of one number. Many (Omega, M_DA) pairs give identical rates,
     so M_DA is not separately identifiable from kinetic data.

Run:
    python -m pcet_engine.benchmarks.mda_from_hessian
"""

import numpy as np

from pcet_engine.core.constants import (
    AMU_TO_AU,
    BOHR_TO_ANGSTROM,
    CM_TO_HARTREE,
    KB_HARTREE,
)
from pcet_engine.core.normal_modes import (
    da_coordinate_statistics,
    identify_da_stretching_mode,
    normal_mode_analysis,
)
from pcet_engine.data.model_hessians import ATOM_MASSES, MODEL_SYSTEMS, build_hessian

T = 298.15

# (Omega cm^-1, M_DA amu, sigma_reported A, source) from the corrected paper.
# tab:gating in paper/pcet_benchmark_v8_corrected.tex, plus the Soudackov
# Model 1 parameters used for the SLO-1 implementation validation.
LITERATURE = {
    "SLO-1":    [(150.0, 14.00, 0.160, "MD, tab:gating"),
                 (132.8, 100.0, None,  "Soudackov Model 1")],
    "SLO-1-DM": [(96.0,  14.00, 0.374, "MD/scaled, tab:gating")],
    "DHFR":     [(380.0, 5.74,  0.106, "QM/MM, tab:gating")],
    "AADH":     [(315.0, 5.85,  0.112, "est. N/C pair")],
    "MADH":     [(350.0, 5.85,  0.114, "est. N/C pair")],
    "GO":       [(310.0, 6.86,  0.102, "est. C/O pair")],
    "TSase":    [(340.0, 5.74,  0.111, "est. C/N hydride")],
}


def sigma_from_omega_M(
    omega_cm: float, M_amu: float, temperature: float = T, quantum: bool = True
) -> float:
    """Harmonic width of R, in angstrom, from a gating (Omega, M) pair.

    quantum=True gives sigma^2 = (hbar/2 M Omega) coth(hbar Omega / 2kT);
    quantum=False gives the classical sigma^2 = kT/(M Omega^2), which is what
    core/fgh.py:analytical_gating_rate_table actually consumes (it builds
    M Omega^2 directly and never forms the coth).
    """
    omega_au = omega_cm * CM_TO_HARTREE
    M_au = M_amu * AMU_TO_AU
    kT = KB_HARTREE * temperature
    if quantum:
        var_bohr2 = (1.0 / (2.0 * M_au * omega_au)) / np.tanh(omega_au / (2.0 * kT))
    else:
        var_bohr2 = kT / (M_au * omega_au ** 2)
    return float(np.sqrt(var_bohr2)) * BOHR_TO_ANGSTROM


def M_for_sigma(
    omega_cm: float, target_sigma: float, temperature: float = T, quantum: bool = True
) -> float:
    """Invert sigma(Omega, M) for M by bisection in log-mass."""
    lo, hi = 1e-3, 1e7
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if sigma_from_omega_M(omega_cm, mid, temperature, quantum) > target_sigma:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def check_sum_rule() -> None:
    """sum_k c_k^2 should equal 1/m_D + 1/m_A for every system."""
    print("=" * 78)
    print("1. SUM RULE:  sum_k c_k^2 == G_RR == 1/m_D + 1/m_A")
    print("=" * 78)
    print(f"{'system':<12} {'1/sum c_k^2':>12} {'mu_2body':>10} {'rel.err':>10}")
    print("-" * 78)

    worst = 0.0
    for name, model in MODEL_SYSTEMS.items():
        hess, geom, elements, masses = build_hessian(model, "reactant")
        stats = da_coordinate_statistics(hess, masses, 0, 2, geom, T)

        m_D = ATOM_MASSES[model.donor_element]
        m_A = ATOM_MASSES[model.acceptor_element]
        mu = m_D * m_A / (m_D + m_A)

        err = abs(stats.M_rigid - mu) / mu
        worst = max(worst, err)
        print(f"{name:<12} {stats.M_rigid:>12.4f} {mu:>10.4f} {err:>10.2e}")

    print("-" * 78)
    print(f"worst relative error: {worst:.2e}")
    print()
    print("The multi-mode effective mass of R is the two-body reduced mass,")
    print("identically, regardless of molecular size. No arrangement of protein")
    print("atoms can make it 100 amu.")
    print()


def per_system_table() -> None:
    """Dominant-mode gating parameters and the parameter-free sigma."""
    print("=" * 78)
    print("2. WHAT THE HESSIAN ACTUALLY GIVES")
    print("=" * 78)
    print(f"{'system':<12} {'Om_dom':>8} {'M_dom':>8} {'M_part':>8} "
          f"{'Om_eff':>8} {'sigma':>8} {'top mode %':>11}")
    print(f"{'':12} {'cm^-1':>8} {'amu':>8} {'amu':>8} {'cm^-1':>8} {'Ang':>8}")
    print("-" * 78)

    for name, model in MODEL_SYSTEMS.items():
        hess, geom, elements, masses = build_hessian(model, "reactant")
        gate = identify_da_stretching_mode(hess, masses, 0, 2, geom)
        stats = da_coordinate_statistics(hess, masses, 0, 2, geom, T)
        top_frac = stats.mode_contributions[0][2] * 100.0

        print(f"{name:<12} {gate.omega_gating:>8.1f} {gate.M_DA:>8.2f} "
              f"{gate.M_DA_participation:>8.2f} {stats.omega_eff_cm:>8.1f} "
              f"{stats.sigma:>8.4f} {top_frac:>10.1f}%")

    print("-" * 78)
    print("M_dom  = 1/c_k^2 for the dominant mode (kinetic-energy matched)")
    print("M_part = participation-weighted mean atomic mass (the OLD formula;")
    print("         a weighted average of masses, so bounded by the heaviest atom)")
    print("sigma  = RMS D-A fluctuation summed over all modes, no mass assumed")
    print()


def redundancy_demo() -> None:
    """Show that (Omega, M_DA) is a redundant parameterisation of sigma."""
    print("=" * 78)
    print("3. (Omega, M_DA) IS REDUNDANT: only sigma reaches the rate")
    print("=" * 78)

    print("SLO-1: the two literature parameter sets, as sigma\n")
    print(f"{'source':<26} {'Omega':>8} {'M_DA':>8} {'sigma':>9} {'sigma_rep':>10}")
    print("-" * 78)
    for omega, M, sig_rep, src in LITERATURE["SLO-1"]:
        sig = sigma_from_omega_M(omega, M)
        rep = f"{sig_rep:.4f}" if sig_rep is not None else "--"
        print(f"{src:<26} {omega:>8.1f} {M:>8.2f} {sig:>9.4f} {rep:>10}")

    print()
    print("The 14 -> 100 amu swing that moves the KIE from 0.6 to 81 is a")
    print("sigma swing. Fitting M_DA at fixed Omega is fitting sigma.\n")

    print("Iso-sigma curves: pairs giving sigma = 0.160 A (SLO-1 WT, tab:gating)\n")
    print(f"{'Omega (cm^-1)':>14} {'required M_DA (amu)':>22}")
    print("-" * 78)
    target = 0.160
    for omega in (100.0, 132.8, 150.0, 200.0, 300.0, 400.0):
        # invert quantum sigma(Omega, M) for M by bisection
        lo, hi = 1e-3, 1e6
        for _ in range(200):
            mid = np.sqrt(lo * hi)
            if sigma_from_omega_M(omega, mid) > target:
                lo = mid
            else:
                hi = mid
        print(f"{omega:>14.1f} {np.sqrt(lo * hi):>22.2f}")

    print("-" * 78)
    print("Every row above is the same physical system as far as the rate is")
    print("concerned. M_DA is not separately identifiable from kinetics.")
    print()


def literature_consistency() -> None:
    """Are the reported (Omega, M_DA, sigma) triples internally consistent?"""
    print("=" * 78)
    print("4. INTERNAL CONSISTENCY OF THE REPORTED GATING TABLE")
    print("=" * 78)
    print(f"{'system':<12} {'Omega':>7} {'M_DA':>7} {'sigma_rep':>10} "
          f"{'sigma_calc':>11} {'ratio':>7}")
    print("-" * 78)

    for name, entries in LITERATURE.items():
        for omega, M, sig_rep, src in entries:
            if sig_rep is None:
                continue
            sig_calc = sigma_from_omega_M(omega, M)
            print(f"{name:<12} {omega:>7.1f} {M:>7.2f} {sig_rep:>10.4f} "
                  f"{sig_calc:>11.4f} {sig_calc / sig_rep:>7.3f}")

    print("-" * 78)
    print("ratio ~ 1 means the reported triple is self-consistent within the")
    print("harmonic model; a large deviation means sigma was taken from MD and")
    print("(Omega, M_DA) back-filled, or vice versa.")
    print()


def rate_engine_check() -> None:
    """Reproduce the paper's M_DA scan, then show it is a sigma scan.

    Uses the same Soudackov Model 1 path as slo1_mutant_series.py, which is
    where the "0.6 to 81" figure in mda_bottleneck_subsection.tex comes from:
    published Morse proton potentials, V_el fitted to the WT rate, no KIE fit.
    """
    from pcet_engine.benchmarks.slo1_mutant_series import (
        MUTANTS, OMEGA_GATING, compute_system,
    )

    D_DA_WT = MUTANTS["WT"]["d_DA"]
    K_H_WT = MUTANTS["WT"]["k_H_exp"]
    T_slo1 = 303.0  # the mutant-series scripts work at the SLO-1 assay temperature

    print("=" * 78)
    print("5. THE M_DA SCAN IS A SIGMA SCAN (Soudackov Model 1 path)")
    print("=" * 78)
    print(f"{'M_DA (amu)':>11} {'sigma (Ang)':>12} {'KIE':>10}   (Omega = "
          f"{OMEGA_GATING} cm^-1, experiment 81)")
    print("-" * 78)

    for M in (7.0, 14.0, 25.0, 50.0, 100.0):
        res = compute_system(D_DA_WT, temp=T_slo1, target_kH=K_H_WT, m_DA=M)
        sig = sigma_from_omega_M(OMEGA_GATING, M, T_slo1, quantum=False)
        print(f"{M:>11.1f} {sig:>12.4f} {res['KIE']:>10.2f}")

    print("-" * 78)
    print("Reproduces mda_bottleneck_subsection.tex: 14 amu -> 0.6, 100 -> 81.")
    print("Monotonic in sigma, not in mass as such.\n")

    print("Iso-sigma pairs on the same path: different (Omega, M_DA), one sigma\n")
    print(f"{'Omega':>8} {'M_DA':>9} {'sigma_cl':>10} {'KIE':>10}")
    print("-" * 78)

    target = sigma_from_omega_M(OMEGA_GATING, 100.0, T_slo1, quantum=False)
    for omega in (80.0, 132.8, 200.0, 320.0):
        M = M_for_sigma(omega, target, T_slo1, quantum=False)
        res = compute_system(D_DA_WT, temp=T_slo1, target_kH=K_H_WT,
                             omega_gating=omega, m_DA=M)
        print(f"{omega:>8.1f} {M:>9.2f} "
              f"{sigma_from_omega_M(omega, M, T_slo1, quantum=False):>10.4f} "
              f"{res['KIE']:>10.2f}")

    print("-" * 78)
    print("A 4x range of Omega and a 16x range of M_DA, one KIE. The kinetics")
    print("constrain sigma and nothing else; M_DA is not separately")
    print("identifiable, so 'report M_DA alongside Omega' asks for a quantity")
    print("that is not independently defined. Report sigma.\n")

    print("Same test holding the QUANTUM sigma fixed instead:\n")
    print(f"{'Omega':>8} {'M_DA':>9} {'sigma_qm':>10} {'sigma_cl':>10} {'KIE':>10}")
    print("-" * 78)
    target_q = sigma_from_omega_M(OMEGA_GATING, 100.0, T_slo1, quantum=True)
    for omega in (80.0, 132.8, 200.0, 320.0):
        M = M_for_sigma(omega, target_q, T_slo1, quantum=True)
        res = compute_system(D_DA_WT, temp=T_slo1, target_kH=K_H_WT,
                             omega_gating=omega, m_DA=M)
        print(f"{omega:>8.1f} {M:>9.2f} "
              f"{sigma_from_omega_M(omega, M, T_slo1, True):>10.4f} "
              f"{sigma_from_omega_M(omega, M, T_slo1, False):>10.4f} "
              f"{res['KIE']:>10.2f}")

    print("-" * 78)
    print("The KIE drifts here because analytical_gating_rate_table builds")
    print("M*Omega^2 directly -- the CLASSICAL width -- while vibronic.py's")
    print("sigma_from_gating() offers a quantum coth branch. The two gating")
    print("paths in the engine do not use the same sigma. Worth reconciling.")
    print()


if __name__ == "__main__":
    check_sum_rule()
    per_system_table()
    redundancy_demo()
    literature_consistency()
    rate_engine_check()
