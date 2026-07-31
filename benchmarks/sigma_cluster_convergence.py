"""
Does the donor-acceptor fluctuation width sigma converge with QM/MM cluster size?

This is the go/no-go experiment for the "report sigma, not M_DA" reframe. If
sigma converges as the cluster grows, sigma is obtainable from a cluster Hessian
(hours of DFT) and gating parameters stop being an MD-scale problem. If it keeps
drifting, MD is unavoidable.

PART A establishes the identity that makes the question tractable:

    sigma^2_classical = kT * s^T H^+ s          (compliance identity)

where s = dR/dx is the Wilson B-vector of the D-A distance and H^+ is the
pseudo-inverse of the Cartesian Hessian on the complement of translations and
rotations. This is just the covariance of a Gaussian with potential (1/2) x^T H x.

The consequence is sharper than the mode-sum argument: the classical
configurational distribution is mass-independent (masses live in the momenta,
which integrate out), so **the classical width of the D-A coordinate cannot
depend on any mass at all**. It is a pure compliance -- a property of the
potential energy surface. M_DA is not merely non-identifiable; classically it
is not a determinant of sigma in the first place. Mass re-enters only through
the quantum zero-point correction, which Part A also quantifies.

PART B answers the convergence question on an anisotropic network model (ANM),
the standard coarse-grained elastic model of a folded protein. Two boundary
conditions bracket the truth:

    frozen  -- atoms outside the cluster held fixed. Too stiff => sigma too small.
    free    -- cluster excised and allowed to translate/rotate. Too floppy =>
               sigma too large.

The true sigma lies between them, so the radius at which the bracket closes is
the QM/MM cluster size a real calculation would need.

Run:
    python -m pcet_engine.benchmarks.sigma_cluster_convergence
"""

import numpy as np

from pcet_engine.core.constants import (
    BOHR_TO_ANGSTROM,
    ANGSTROM_TO_BOHR,
    KB_HARTREE,
)
from pcet_engine.core.normal_modes import da_coordinate_statistics
from pcet_engine.data.model_hessians import MODEL_SYSTEMS, build_hessian

T = 298.15
RNG = np.random.default_rng(20260730)


# =====================================================================
# PART A -- the compliance identity
# =====================================================================

def b_vector(n_atoms: int, donor_idx: int, acceptor_idx: int, e_DA: np.ndarray) -> np.ndarray:
    """Wilson B-vector for the D-A distance: dR/dx, dimensionless."""
    s = np.zeros(3 * n_atoms)
    s[3 * acceptor_idx: 3 * acceptor_idx + 3] = e_DA
    s[3 * donor_idx: 3 * donor_idx + 3] = -e_DA
    return s


def compliance_sigma(
    hessian: np.ndarray,
    geometry: np.ndarray,
    donor_idx: int,
    acceptor_idx: int,
    temperature: float = T,
    rcond: float = 1e-8,
) -> float:
    """sigma (angstrom) from kT * s^T H^+ s. No masses anywhere."""
    r_DA = geometry[acceptor_idx] - geometry[donor_idx]
    e_DA = r_DA / np.linalg.norm(r_DA)
    s = b_vector(len(geometry), donor_idx, acceptor_idx, e_DA)

    H_pinv = np.linalg.pinv(0.5 * (hessian + hessian.T), rcond=rcond)
    var_bohr2 = KB_HARTREE * temperature * float(s @ H_pinv @ s)
    return float(np.sqrt(max(var_bohr2, 0.0))) * BOHR_TO_ANGSTROM


def part_a() -> None:
    print("=" * 78)
    print("PART A. sigma^2 = kT * s^T H^+ s   (mass-free compliance identity)")
    print("=" * 78)
    print(f"{'system':<12} {'mode-sum cl.':>13} {'compliance':>12} {'rel.err':>10} "
          f"{'quantum':>10} {'ZPE infl.':>10}")
    print("-" * 78)

    worst = 0.0
    for name, model in MODEL_SYSTEMS.items():
        hess, geom, elements, masses = build_hessian(model, "reactant")
        stats = da_coordinate_statistics(hess, masses, 0, 2, geom, T)
        sig_compliance = compliance_sigma(hess, geom, 0, 2, T)

        err = abs(sig_compliance - stats.sigma_classical) / stats.sigma_classical
        worst = max(worst, err)
        infl = stats.sigma / stats.sigma_classical

        print(f"{name:<12} {stats.sigma_classical:>13.5f} {sig_compliance:>12.5f} "
              f"{err:>10.2e} {stats.sigma:>10.5f} {infl:>9.3f}x")

    print("-" * 78)
    print(f"worst relative error: {worst:.2e}")
    print()
    print("The classical width is a pure compliance of the potential -- no mass")
    print("appears. Mass enters only via the quantum ZPE inflation in the last")
    print("column. So M_DA is not a determinant of sigma classically at all.")
    print()


# =====================================================================
# PART B -- cluster-size convergence on an elastic network
# =====================================================================

def build_globule(n_target: int, spacing: float = 3.8) -> np.ndarray:
    """Compact protein-like packing of pseudo-residues on an FCC lattice."""
    a = spacing * np.sqrt(2.0)
    reps = int(np.ceil((n_target / 4.0) ** (1.0 / 3.0))) + 3
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]) * a

    pts = []
    for i in range(-reps, reps + 1):
        for j in range(-reps, reps + 1):
            for k in range(-reps, reps + 1):
                origin = np.array([i, j, k]) * a
                for b in basis:
                    pts.append(origin + b)
    pts = np.array(pts)

    # keep the n_target closest to the centre -> compact globule
    d = np.linalg.norm(pts, axis=1)
    keep = np.argsort(d)[:n_target]
    coords = pts[keep]
    # slight disorder so the lattice does not create spurious degeneracies
    coords = coords + RNG.normal(0.0, 0.15, coords.shape)
    return coords - coords.mean(axis=0)


def anm_hessian(
    coords: np.ndarray,
    cutoff: float = 13.0,
    gamma: float = 1.0,
    exclude: tuple[int, int] | None = None,
) -> np.ndarray:
    """Standard anisotropic network model Hessian (Atilgan/Bahar).

    exclude: an (i, j) pair to leave unconnected. Used to remove the direct
    donor-acceptor spring so that all D-A stiffness is transmitted through the
    surrounding network -- the situation in an active site, where D and A are
    held in place by the protein rather than bonded to one another.
    """
    n = len(coords)
    H = np.zeros((3 * n, 3 * n))
    ex = frozenset([exclude, exclude[::-1]]) if exclude else frozenset()
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) in ex:
                continue
            d_vec = coords[j] - coords[i]
            d = np.linalg.norm(d_vec)
            if d > cutoff or d < 1e-8:
                continue
            block = gamma * np.outer(d_vec, d_vec) / (d * d)
            H[3 * i:3 * i + 3, 3 * j:3 * j + 3] = -block
            H[3 * j:3 * j + 3, 3 * i:3 * i + 3] = -block
            H[3 * i:3 * i + 3, 3 * i:3 * i + 3] += block
            H[3 * j:3 * j + 3, 3 * j:3 * j + 3] += block
    return H


def pick_da_pair(coords: np.ndarray) -> tuple[int, int]:
    """Two central residues at a typical D-A separation."""
    d_from_centre = np.linalg.norm(coords, axis=1)
    donor = int(np.argmin(d_from_centre))
    d_from_donor = np.linalg.norm(coords - coords[donor], axis=1)
    candidates = np.where((d_from_donor > 3.0) & (d_from_donor < 5.5))[0]
    acceptor = int(candidates[np.argmin(d_from_centre[candidates])])
    return donor, acceptor


def compliance_from_H(H: np.ndarray, s: np.ndarray, free: bool) -> float:
    """s^T H^+ s. free=True uses a pseudo-inverse (6 zero modes present)."""
    if free:
        return float(s @ np.linalg.pinv(0.5 * (H + H.T), rcond=1e-8) @ s)
    return float(s @ np.linalg.solve(0.5 * (H + H.T), s))


def convergence_scan(
    coords: np.ndarray,
    donor: int,
    acceptor: int,
    cutoff: float,
    direct_spring: bool,
    label: str,
) -> None:
    """Frozen/free compliance bracket vs cluster radius for one condition."""
    r_DA = coords[acceptor] - coords[donor]
    d_DA = float(np.linalg.norm(r_DA))
    e_DA = r_DA / d_DA
    midpoint = 0.5 * (coords[donor] + coords[acceptor])

    exclude = None if direct_spring else (min(donor, acceptor), max(donor, acceptor))
    H_full = anm_hessian(coords, cutoff, exclude=exclude)
    s_full = b_vector(len(coords), donor, acceptor, e_DA)
    c_ref = compliance_from_H(H_full, s_full, free=True)

    print(f"\n--- {label} ---")
    print(f"    ANM cutoff {cutoff:.0f} A, direct D-A spring: "
          f"{'present' if direct_spring else 'REMOVED'}, "
          f"whole-globule compliance {c_ref:.6f}")
    print(f"{'R_cut (A)':>10} {'n_atoms':>8} {'frozen/ref':>11} {'free/ref':>10} "
          f"{'sigma bracket':>14}")
    print("-" * 78)

    d_mid = np.linalg.norm(coords - midpoint, axis=1)
    for R_cut in (5.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0):
        idx = np.where(d_mid <= R_cut)[0]
        if donor not in idx or acceptor not in idx or len(idx) == len(coords):
            continue

        dof = np.concatenate([[3 * i, 3 * i + 1, 3 * i + 2] for i in idx])
        local = {a: k for k, a in enumerate(idx)}
        s_sub = b_vector(len(idx), local[donor], local[acceptor], e_DA)

        sub_exclude = (None if direct_spring
                       else (min(local[donor], local[acceptor]),
                             max(local[donor], local[acceptor])))

        # frozen boundary: submatrix of the full Hessian (outside atoms fixed)
        c_frozen = compliance_from_H(H_full[np.ix_(dof, dof)], s_sub, free=False)
        # free cluster: rebuild the ANM from the included atoms alone
        H_free = anm_hessian(coords[idx], cutoff, exclude=sub_exclude)
        c_free = compliance_from_H(H_free, s_sub, free=True)

        print(f"{R_cut:>10.1f} {len(idx):>8d} {c_frozen / c_ref:>11.3f} "
              f"{c_free / c_ref:>10.3f} {np.sqrt(c_free / c_frozen):>13.2f}x")


def part_b(n_residues: int = 700) -> None:
    print("=" * 78)
    print(f"PART B. Does sigma converge with cluster radius? (ANM, {n_residues} residues)")
    print("=" * 78)

    coords = build_globule(n_residues)
    donor, acceptor = pick_da_pair(coords)
    d_DA = float(np.linalg.norm(coords[acceptor] - coords[donor]))
    print(f"D-A separation {d_DA:.2f} A, globule radius "
          f"{np.linalg.norm(coords, axis=1).max():.1f} A")
    print("sigma ~ sqrt(compliance); the cluster is converged where the")
    print("frozen/free bracket closes on 1.")

    convergence_scan(coords, donor, acceptor, 13.0, True,
                     "(a) D-A directly spring-coupled, dense network")
    convergence_scan(coords, donor, acceptor, 13.0, False,
                     "(b) D-A coupled only through the scaffold [realistic]")
    convergence_scan(coords, donor, acceptor, 8.0, False,
                     "(c) as (b), sparser network (cutoff 8 A)")
    print()


def part_c(n_residues: int = 700, n_pairs: int = 8, cutoff: float = 8.0) -> None:
    """Is the fast frozen-boundary convergence specific to one D-A pair?"""
    print("=" * 78)
    print(f"PART C. Robustness over {n_pairs} independent D-A pairs "
          f"(cutoff {cutoff:.0f} A, no direct spring)")
    print("=" * 78)
    print(f"{'pair':>5} {'d_DA':>7} {'frozen/ref @5A':>15} {'@8A':>8} {'@12A':>8} "
          f"{'R_cut for bracket<1.05':>24}")
    print("-" * 78)

    coords = build_globule(n_residues)
    d_centre = np.linalg.norm(coords, axis=1)
    core = np.where(d_centre < 8.0)[0]

    rows = []
    for p in range(n_pairs):
        donor = int(core[p % len(core)])
        d_from_donor = np.linalg.norm(coords - coords[donor], axis=1)
        cand = np.where((d_from_donor > 3.0) & (d_from_donor < 5.5))[0]
        acceptor = int(cand[p % len(cand)])
        if acceptor == donor:
            continue

        r_DA = coords[acceptor] - coords[donor]
        d_DA = float(np.linalg.norm(r_DA))
        e_DA = r_DA / d_DA
        midpoint = 0.5 * (coords[donor] + coords[acceptor])
        exclude = (min(donor, acceptor), max(donor, acceptor))

        H_full = anm_hessian(coords, cutoff, exclude=exclude)
        c_ref = compliance_from_H(
            H_full, b_vector(len(coords), donor, acceptor, e_DA), free=True)

        d_mid = np.linalg.norm(coords - midpoint, axis=1)
        frozen_at = {}
        r_closed = None
        for R_cut in (5.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0):
            idx = np.where(d_mid <= R_cut)[0]
            if donor not in idx or acceptor not in idx or len(idx) == len(coords):
                continue
            dof = np.concatenate([[3 * i, 3 * i + 1, 3 * i + 2] for i in idx])
            local = {a: k for k, a in enumerate(idx)}
            s_sub = b_vector(len(idx), local[donor], local[acceptor], e_DA)
            sub_ex = (min(local[donor], local[acceptor]),
                      max(local[donor], local[acceptor]))

            c_fr = compliance_from_H(H_full[np.ix_(dof, dof)], s_sub, free=False)
            c_fe = compliance_from_H(
                anm_hessian(coords[idx], cutoff, exclude=sub_ex), s_sub, free=True)

            frozen_at[R_cut] = c_fr / c_ref
            if r_closed is None and np.sqrt(c_fe / c_fr) < 1.05:
                r_closed = R_cut

        rows.append((d_DA, frozen_at.get(5.0), frozen_at.get(8.0),
                     frozen_at.get(12.0), r_closed))
        print(f"{p:>5d} {d_DA:>7.2f} {frozen_at.get(5.0, float('nan')):>15.3f} "
              f"{frozen_at.get(8.0, float('nan')):>8.3f} "
              f"{frozen_at.get(12.0, float('nan')):>8.3f} "
              f"{(str(r_closed) + ' A') if r_closed else '>18 A':>24}")

    fr5 = [r[1] for r in rows if r[1] is not None]
    print("-" * 78)
    print(f"frozen-boundary accuracy at a 5 A cluster: "
          f"{np.mean(fr5):.3f} +/- {np.std(fr5):.3f} of converged "
          f"(worst {min(fr5):.3f})")
    print()


def heterogeneous_hessian(
    coords: np.ndarray,
    mode: str,
    cutoff: float = 8.0,
    exclude: tuple[int, int] | None = None,
    hinge_normal: np.ndarray | None = None,
    hinge_soft: float = 0.01,
) -> np.ndarray:
    """ANM with non-uniform spring constants.

    mode:
      'uniform'  -- gamma = 1 (baseline)
      'exp'      -- gamma = exp(-(d/4A)^2), Hinsen-style distance weighting
      'invd6'    -- gamma = (d/4A)^-6, Jernigan-style
      'lognorm'  -- gamma lognormal(sigma=1.5), strong random heterogeneity
      'hinge'    -- uniform, except springs crossing a plane scaled by hinge_soft,
                    which creates a genuine soft global hinge mode
    """
    n = len(coords)
    H = np.zeros((3 * n, 3 * n))
    ex = frozenset([exclude, exclude[::-1]]) if exclude else frozenset()
    side = None
    if mode == "hinge":
        side = coords @ hinge_normal > 0.0
    lg = RNG.lognormal(0.0, 1.5, size=(n, n)) if mode == "lognorm" else None

    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) in ex:
                continue
            d_vec = coords[j] - coords[i]
            d = np.linalg.norm(d_vec)
            if d > cutoff or d < 1e-8:
                continue

            if mode == "uniform":
                g = 1.0
            elif mode == "exp":
                g = np.exp(-((d / 4.0) ** 2))
            elif mode == "invd6":
                g = (d / 4.0) ** -6
            elif mode == "lognorm":
                g = float(lg[min(i, j), max(i, j)])
            elif mode == "hinge":
                g = hinge_soft if side[i] != side[j] else 1.0
            else:
                raise ValueError(mode)

            block = g * np.outer(d_vec, d_vec) / (d * d)
            H[3 * i:3 * i + 3, 3 * j:3 * j + 3] = -block
            H[3 * j:3 * j + 3, 3 * i:3 * i + 3] = -block
            H[3 * i:3 * i + 3, 3 * i:3 * i + 3] += block
            H[3 * j:3 * j + 3, 3 * j:3 * j + 3] += block
    return H


def part_d(n_residues: int = 700) -> None:
    """Does the fast frozen-boundary convergence survive soft / heterogeneous springs?

    The worry about part B is that uniform springs suppress the soft collective
    modes real proteins have. The sharpest version of that worry is a domain
    hinge with the D-A pair straddling it -- then a global soft mode DOES modulate
    the D-A distance directly. Both cases are tested.
    """
    print("=" * 78)
    print("PART D. Soft and heterogeneous networks (the ANM caveat)")
    print("=" * 78)

    coords = build_globule(n_residues)
    normal = np.array([1.0, 0.0, 0.0])

    def scan(label: str, mode: str, donor: int, acceptor: int) -> None:
        r = coords[acceptor] - coords[donor]
        e_DA = r / np.linalg.norm(r)
        mid = 0.5 * (coords[donor] + coords[acceptor])
        exclude = (min(donor, acceptor), max(donor, acceptor))

        H_full = heterogeneous_hessian(coords, mode, exclude=exclude,
                                       hinge_normal=normal)
        c_ref = compliance_from_H(
            H_full, b_vector(len(coords), donor, acceptor, e_DA), free=True)

        d_mid = np.linalg.norm(coords - mid, axis=1)
        out = []
        for R_cut in (5.0, 8.0, 12.0, 16.0):
            idx = np.where(d_mid <= R_cut)[0]
            if donor not in idx or acceptor not in idx or len(idx) == len(coords):
                out.append(float("nan"))
                continue
            dof = np.concatenate([[3 * i, 3 * i + 1, 3 * i + 2] for i in idx])
            local = {a: k for k, a in enumerate(idx)}
            s_sub = b_vector(len(idx), local[donor], local[acceptor], e_DA)
            c_fr = compliance_from_H(H_full[np.ix_(dof, dof)], s_sub, free=False)
            out.append(c_fr / c_ref)
        print(f"{label:<42} " + " ".join(f"{v:>7.3f}" for v in out))

    # (i) D and A in the same region
    d_centre = np.linalg.norm(coords, axis=1)
    donor = int(np.argmin(d_centre))
    dd = np.linalg.norm(coords - coords[donor], axis=1)
    same = np.where((dd > 3.0) & (dd < 5.5)
                    & ((coords @ normal > 0) == (coords[donor] @ normal > 0)))[0]
    acc_same = int(same[np.argmin(d_centre[same])])

    # (ii) D and A straddling the hinge plane -- the adversarial case
    strad = np.where((dd > 3.0) & (dd < 5.5)
                     & ((coords @ normal > 0) != (coords[donor] @ normal > 0)))[0]
    acc_strad = int(strad[np.argmin(d_centre[strad])]) if len(strad) else acc_same

    print(f"{'frozen-cluster compliance / converged':<42} "
          f"{'5 A':>7} {'8 A':>7} {'12 A':>7} {'16 A':>7}")
    print("-" * 78)
    for mode in ("uniform", "exp", "invd6", "lognorm"):
        scan(f"  {mode:<10} (D,A same side)", mode, donor, acc_same)
    print()
    scan("  hinge x0.01 (D,A same side)", "hinge", donor, acc_same)
    scan("  hinge x0.01 (D,A STRADDLING hinge)", "hinge", donor, acc_strad)
    print("-" * 78)
    print("Heterogeneity slows convergence but does not break it: even lognormal")
    print("springs reach 0.98 by 12 A. A soft hinge is harmless while D and A sit")
    print("on the SAME side of it.")
    print()
    print("But when the D-A pair STRADDLES the soft mode the embedded cluster fails")
    print("outright -- still 41% low in compliance at 16 A, and not converging. The")
    print("D-A distance is then modulated by a global degree of freedom that no")
    print("local cluster contains, and MD is unavoidable.")
    print()
    print("=> PRE-SCREEN, do not assume. Cheap ANM low-frequency modes of the whole")
    print("   protein, projected on the D-A axis: if a soft collective mode carries")
    print("   significant D-A character, the cluster route is invalid for that")
    print("   system. Otherwise a ~8-12 A embedded cluster suffices.")
    print()


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
    part_d()
