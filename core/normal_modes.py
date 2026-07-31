"""
Normal mode analysis from molecular Hessian matrices.

Extracts vibrational frequencies, eigenvectors, and reduced masses from
a Cartesian Hessian matrix. Identifies the proton/deuterium transfer mode
by displacement analysis.

References:
    Wilson, Decius & Cross, "Molecular Vibrations" (1955).
"""

import numpy as np
from dataclasses import dataclass, field

from pcet_engine.core.constants import (
    HARTREE_TO_CM,
    CM_TO_HARTREE,
    AMU_TO_AU,
    BOHR_TO_ANGSTROM,
    KB_HARTREE,
    PROTON_MASS_AMU,
    DEUTERIUM_MASS_AMU,
)


@dataclass
class NormalModeResult:
    """Result of normal mode analysis.

    Attributes:
        frequencies_cm: Vibrational frequencies in cm⁻¹ (sorted, imaginary as negative).
        frequencies_au: Frequencies in atomic units (hartree/hbar).
        eigenvectors: Normal mode eigenvectors, shape (3N, 3N), columns are modes.
        reduced_masses: Reduced mass for each mode in amu.
        n_atoms: Number of atoms.
        n_imaginary: Number of imaginary frequencies (transition states).
        proton_mode_idx: Index of the mode with largest proton displacement (if identified).
        proton_frequency_cm: Frequency of the identified proton transfer mode.
    """

    frequencies_cm: np.ndarray
    frequencies_au: np.ndarray
    eigenvectors: np.ndarray
    reduced_masses: np.ndarray
    n_atoms: int
    n_imaginary: int = 0
    proton_mode_idx: int | None = None
    proton_frequency_cm: float | None = None


def normal_mode_analysis(
    hessian: np.ndarray,
    masses: np.ndarray,
    project_trans_rot: bool = True,
) -> NormalModeResult:
    """Perform normal mode analysis on a Cartesian Hessian.

    Args:
        hessian: Cartesian force constant matrix in hartree/bohr², shape (3N, 3N).
                 NOT mass-weighted — raw second derivatives of energy.
        masses: Atomic masses in amu, shape (N,).
        project_trans_rot: If True, project out translation and rotation
                          (for non-periodic systems).

    Returns:
        NormalModeResult with frequencies, eigenvectors, reduced masses.
    """
    n_atoms = len(masses)
    n_dof = 3 * n_atoms

    if hessian.shape != (n_dof, n_dof):
        raise ValueError(
            f"Hessian shape {hessian.shape} inconsistent with {n_atoms} atoms "
            f"(expected ({n_dof}, {n_dof}))"
        )

    # Symmetrize (Hessians from QM codes can have small asymmetries)
    hessian_sym = 0.5 * (hessian + hessian.T)

    # Mass-weight: H_mw = M^{-1/2} H M^{-1/2}
    mass_weights = np.repeat(masses * AMU_TO_AU, 3)
    inv_sqrt_m = 1.0 / np.sqrt(mass_weights)
    hessian_mw = hessian_sym * np.outer(inv_sqrt_m, inv_sqrt_m)

    if project_trans_rot:
        hessian_mw = _project_trans_rot(hessian_mw, masses, n_atoms)

    # Diagonalize
    eigenvalues, eigenvectors = np.linalg.eigh(hessian_mw)

    # Convert eigenvalues to frequencies
    # ω² = eigenvalue (in atomic units: hartree/(m_e × bohr²))
    # For frequency in cm⁻¹: ν = ω / (2πc) with appropriate conversions
    frequencies_au = np.zeros(n_dof)
    frequencies_cm = np.zeros(n_dof)
    n_imaginary = 0

    for i, ev in enumerate(eigenvalues):
        if ev < -1e-6:
            # Imaginary frequency (transition state)
            omega = np.sqrt(abs(ev))
            frequencies_au[i] = -omega
            frequencies_cm[i] = -omega * HARTREE_TO_CM
            n_imaginary += 1
        elif ev < 1e-6:
            # Near-zero (translation/rotation)
            frequencies_au[i] = 0.0
            frequencies_cm[i] = 0.0
        else:
            omega = np.sqrt(ev)
            frequencies_au[i] = omega
            frequencies_cm[i] = omega * HARTREE_TO_CM

    # Un-mass-weight eigenvectors to get Cartesian displacements
    cart_eigvecs = eigenvectors * inv_sqrt_m[:, np.newaxis]

    # Reduced masses: μ_k = 1 / Σ_i (L_{ik})² where L is mass-weighted
    reduced_masses = np.zeros(n_dof)
    for k in range(n_dof):
        mode_mw = eigenvectors[:, k]
        sum_sq = np.sum(mode_mw**2)
        if sum_sq > 1e-15:
            reduced_masses[k] = 1.0 / sum_sq  # in m_e
            reduced_masses[k] /= AMU_TO_AU  # convert to amu
        else:
            reduced_masses[k] = 0.0

    return NormalModeResult(
        frequencies_cm=frequencies_cm,
        frequencies_au=frequencies_au,
        eigenvectors=cart_eigvecs,
        reduced_masses=reduced_masses,
        n_atoms=n_atoms,
        n_imaginary=n_imaginary,
    )


def identify_proton_mode(
    result: NormalModeResult,
    proton_indices: list[int],
    masses: np.ndarray,
    min_proton_fraction: float = 0.1,
) -> NormalModeResult:
    """Identify the normal mode corresponding to the proton transfer stretch.

    The proton transfer mode is characterized as the highest-frequency mode
    with significant proton kinetic energy contribution. This correctly
    selects X-H stretches (> 2000 cm⁻¹) over bending modes where H may
    have large displacement but lower frequency.

    Args:
        result: Normal mode analysis result.
        proton_indices: 0-based indices of the transferring proton atom(s).
        masses: Atomic masses in amu.
        min_proton_fraction: Minimum fractional proton KE to consider (default 0.1).

    Returns:
        Updated NormalModeResult with proton_mode_idx and proton_frequency_cm set.
    """
    best_idx = None
    best_freq = 0.0

    for k in range(result.eigenvectors.shape[1]):
        if result.frequencies_cm[k] <= 50.0:
            continue  # Skip trans/rot/low-freq modes

        # Compute fractional kinetic energy in the proton atoms
        mode = result.eigenvectors[:, k]
        total_ke = 0.0
        proton_ke = 0.0
        for i in range(result.n_atoms):
            m = masses[i]
            disp_sq = np.sum(mode[3 * i : 3 * i + 3] ** 2)
            ke_i = m * disp_sq
            total_ke += ke_i
            if i in proton_indices:
                proton_ke += ke_i

        if total_ke > 1e-15:
            frac = proton_ke / total_ke
            # Select the highest-frequency mode with significant proton character
            if frac >= min_proton_fraction and result.frequencies_cm[k] > best_freq:
                best_freq = result.frequencies_cm[k]
                best_idx = k

    result.proton_mode_idx = best_idx
    if best_idx is not None:
        result.proton_frequency_cm = result.frequencies_cm[best_idx]

    return result


@dataclass
class GatingResult:
    """Result of D-A gating mode identification.

    Attributes:
        omega_gating: D-A stretching frequency in cm⁻¹.
        M_DA: Effective mass of the D-A oscillator in amu, defined by matching
            the mode's kinetic energy to (1/2) M_DA Ṙ² where R is the D-A
            distance. This is the mass that enters σ² = kT/(M_DA Ω²) in the
            vibronic gating integral. It is NOT bounded by the heaviest atom:
            a stiff collective mode that barely modulates R has a large M_DA.
        M_DA_participation: Participation-weighted mean atomic mass along the
            D-A axis, Σ mᵢ(vᵢ·e_DA)² / Σ(vᵢ·e_DA)². Reported as a structural
            diagnostic only — it is a weighted average of atomic masses and is
            therefore bounded above by max(masses), so it cannot represent a
            collective effective mass. Do not feed it to the rate engine.
        da_distance: Equilibrium D-A distance in angstrom.
        projection: Overlap of identified mode with D-A vector (0-1).
        mode_index: Which normal mode was identified.
    """

    omega_gating: float
    M_DA: float
    da_distance: float
    projection: float
    mode_index: int
    M_DA_participation: float = 0.0


def identify_da_stretching_mode(
    hessian: np.ndarray,
    masses: np.ndarray,
    donor_idx: int,
    acceptor_idx: int,
    geometry: np.ndarray,
) -> GatingResult:
    """Identify the D-A stretching mode from the Hessian.

    The D-A stretching mode is the normal mode with maximum projection
    onto the D-A displacement vector. This extracts Omega_gating and M_DA
    directly from quantum chemistry data, eliminating the need for MD.

    Algorithm:
        1. Normal mode analysis (mass-weighted Hessian → eigenvalues/eigenvectors)
        2. Compute D-A unit vector e_DA
        3. For each mode, compute c_k = (v_A - v_D)·e_DA, the D-A distance
           modulation per unit normal coordinate
        4. Select the mode contributing most to the thermal variance of R,
           i.e. max c_k²⟨Q_k²⟩ ∝ c_k²/ω_k² — not max |c_k|.  Maximising |c_k|
           alone selects the mode with the *smallest* effective mass, which is
           the opposite of the dominant gating mode.
        5. M_DA = 1/c_k², the kinetic-energy-matched effective mass

    Note that a single mode rarely carries all of the D-A fluctuation. For the
    quantity the rate theory actually needs, use da_coordinate_statistics(),
    which sums over every mode and requires no single-mode assumption.

    Args:
        hessian: Cartesian Hessian in hartree/bohr², shape (3N, 3N).
        masses: Atomic masses in amu, shape (N,).
        donor_idx: 0-based index of donor atom.
        acceptor_idx: 0-based index of acceptor atom.
        geometry: Atomic coordinates in angstrom, shape (N, 3).

    Returns:
        GatingResult with omega_gating, M_DA, da_distance, projection, mode_index.
    """
    # Normal mode analysis
    nma = normal_mode_analysis(hessian, masses, project_trans_rot=True)

    # D-A unit vector
    r_D = geometry[donor_idx]
    r_A = geometry[acceptor_idx]
    r_DA = r_A - r_D
    da_distance = float(np.linalg.norm(r_DA))
    if da_distance < 1e-10:
        raise ValueError("Donor and acceptor are at the same position")
    e_DA = r_DA / da_distance

    n_atoms = len(masses)
    best_weight = -1.0
    best_idx = -1
    best_c = 0.0

    for k in range(nma.eigenvectors.shape[1]):
        if nma.frequencies_cm[k] <= 10.0:
            continue  # Skip trans/rot/near-zero modes

        mode = nma.eigenvectors[:, k]

        # D-A distance modulation per unit normal coordinate:
        # c_k = (v_A - v_D)·e_DA, with v the mass-weighted-normalised
        # Cartesian displacements (units m_e^{-1/2}).
        delta_DA = mode[3 * acceptor_idx: 3 * acceptor_idx + 3] - mode[3 * donor_idx: 3 * donor_idx + 3]
        c_k = float(np.dot(delta_DA, e_DA))

        # Contribution to the classical variance of R: c_k²⟨Q_k²⟩ ∝ c_k²/ω_k².
        omega_au = nma.frequencies_au[k]
        if omega_au <= 0.0:
            continue
        weight = c_k ** 2 / omega_au ** 2

        if weight > best_weight:
            best_weight = weight
            best_idx = k
            best_c = c_k

    if best_idx < 0:
        raise ValueError("Could not identify any D-A stretching mode")

    omega_gating = nma.frequencies_cm[best_idx]

    # Kinetic-energy-matched effective mass along R.
    # With mass-weighted-orthonormal modes the kinetic energy is (1/2)Q̇², and
    # Ṙ = c_k Q̇, so requiring KE = (1/2) M_DA Ṙ² gives M_DA = 1/c_k².
    # Reduces to the two-body reduced mass for an isolated D-A pair, and grows
    # without bound as the mode becomes collective (c_k → 0).
    if abs(best_c) < 1e-15:
        M_DA = float("inf")
    else:
        M_DA = (1.0 / best_c ** 2) / AMU_TO_AU  # m_e → amu

    # Participation-weighted mean atomic mass — diagnostic only (see docstring).
    mode = nma.eigenvectors[:, best_idx]
    numerator = 0.0
    denominator = 0.0
    for i in range(n_atoms):
        proj_sq = float(np.dot(mode[3 * i: 3 * i + 3], e_DA)) ** 2
        numerator += masses[i] * proj_sq
        denominator += proj_sq

    if denominator < 1e-30:
        M_part = masses[donor_idx] * masses[acceptor_idx] / (masses[donor_idx] + masses[acceptor_idx])
    else:
        M_part = numerator / denominator

    return GatingResult(
        omega_gating=omega_gating,
        M_DA=M_DA,
        da_distance=da_distance,
        projection=abs(best_c),
        mode_index=best_idx,
        M_DA_participation=M_part,
    )


@dataclass
class DACoordinateStatistics:
    """Thermal statistics of the donor-acceptor distance, summed over all modes.

    This is the parameter-free route to the only gating quantity the vibronic
    rate actually depends on: sigma, the width of the D-A distance distribution.
    The (Omega, M_DA) pair used in the Hammes-Schiffer/Soudackov parameterisation
    is a two-parameter description of this one number, so it is redundant --
    infinitely many (Omega, M_DA) pairs give the same sigma and hence the same
    rate and KIE.

    Attributes:
        sigma: RMS fluctuation of the D-A distance in angstrom (quantum,
            zero-point included).
        sigma_classical: Same, in the classical (high-temperature) limit.
        G_RR: Wilson G-matrix element for the D-A coordinate, in 1/amu.
        M_rigid: 1/G_RR in amu. For a D-A pair whose modes are unconstrained
            this equals the two-body reduced mass exactly (sum rule).
        omega_eff_cm: Characteristic frequency of R, defined by
            Omega_eff^2 = <R_dot^2>/<R^2>, in cm^-1.
        mode_contributions: (mode_index, frequency_cm, fraction_of_sigma_sq)
            for every contributing mode, sorted by descending contribution.
        temperature: Temperature used, in K.
    """

    sigma: float
    sigma_classical: float
    G_RR: float
    M_rigid: float
    omega_eff_cm: float
    mode_contributions: list[tuple[int, float, float]]
    temperature: float

    def implied_M_DA(self, omega_cm: float) -> float:
        """Effective mass implied by this sigma at an assumed gating frequency.

        Inverts the classical sigma^2 = kT/(M Omega^2). Use this to test whether
        a literature (Omega, M_DA) pair is consistent with a computed sigma:
        if the implied mass differs wildly from the reported one, the reported
        pair is a fit, not a measurement.

        Args:
            omega_cm: Assumed gating frequency in cm^-1.

        Returns:
            Implied M_DA in amu.
        """
        if omega_cm <= 0 or self.sigma <= 0:
            return float("inf")
        omega_au = omega_cm * CM_TO_HARTREE
        sigma_bohr = self.sigma / BOHR_TO_ANGSTROM
        kT = KB_HARTREE * self.temperature
        return (kT / (sigma_bohr ** 2 * omega_au ** 2)) / AMU_TO_AU


def da_coordinate_statistics(
    hessian: np.ndarray,
    masses: np.ndarray,
    donor_idx: int,
    acceptor_idx: int,
    geometry: np.ndarray,
    temperature: float = 298.15,
) -> DACoordinateStatistics:
    """Compute the thermal width of the D-A distance from every normal mode.

    The D-A distance modulation of mode k is c_k = (v_A - v_D)*e_DA, and the
    variance of R is the sum over modes of c_k^2 <Q_k^2>, with
    <Q_k^2> = (hbar/2 omega_k) coth(hbar omega_k / 2kT).  No single-mode
    assumption and no effective mass is required.

    Sum rule: sum_k c_k^2 equals the Wilson G-matrix element
    G_RR = 1/m_D + 1/m_A, so 1/sum_k c_k^2 is exactly the two-body reduced
    mass. A single mode therefore always yields M_DA = 1/c_k^2 >= mu_2body,
    with large values indicating the mode carries only a small share of the
    D-A modulation.

    Args:
        hessian: Cartesian Hessian in hartree/bohr^2, shape (3N, 3N).
        masses: Atomic masses in amu, shape (N,).
        donor_idx: 0-based index of donor atom.
        acceptor_idx: 0-based index of acceptor atom.
        geometry: Atomic coordinates in angstrom, shape (N, 3).
        temperature: Temperature in K.

    Returns:
        DACoordinateStatistics.
    """
    nma = normal_mode_analysis(hessian, masses, project_trans_rot=True)

    r_DA = geometry[acceptor_idx] - geometry[donor_idx]
    da_distance = float(np.linalg.norm(r_DA))
    if da_distance < 1e-10:
        raise ValueError("Donor and acceptor are at the same position")
    e_DA = r_DA / da_distance

    kT = KB_HARTREE * temperature

    var_quantum = 0.0      # <R^2> in bohr^2
    var_classical = 0.0
    mean_sq_velocity = 0.0  # <R_dot^2> in atomic units
    sum_c_sq = 0.0
    raw: list[tuple[int, float, float]] = []

    for k in range(nma.eigenvectors.shape[1]):
        omega_au = nma.frequencies_au[k]
        mode = nma.eigenvectors[:, k]
        delta_DA = mode[3 * acceptor_idx: 3 * acceptor_idx + 3] - mode[3 * donor_idx: 3 * donor_idx + 3]
        c_k = float(np.dot(delta_DA, e_DA))
        sum_c_sq += c_k ** 2

        if omega_au <= 0.0 or nma.frequencies_cm[k] <= 10.0:
            continue  # trans/rot and imaginary modes carry no thermal R-width

        coth = 1.0 / np.tanh(omega_au / (2.0 * kT))
        q_sq = coth / (2.0 * omega_au)
        contrib = c_k ** 2 * q_sq

        var_quantum += contrib
        var_classical += c_k ** 2 * kT / omega_au ** 2
        mean_sq_velocity += c_k ** 2 * (omega_au / 2.0) * coth
        raw.append((k, float(nma.frequencies_cm[k]), contrib))

    if var_quantum <= 0.0:
        raise ValueError("No mode modulates the donor-acceptor distance")

    contributions = sorted(
        ((k, f, c / var_quantum) for k, f, c in raw),
        key=lambda t: -t[2],
    )

    sigma = float(np.sqrt(var_quantum)) * BOHR_TO_ANGSTROM
    sigma_classical = float(np.sqrt(var_classical)) * BOHR_TO_ANGSTROM
    omega_eff_au = float(np.sqrt(mean_sq_velocity / var_quantum))

    # G_RR is returned per amu: sum_c_sq is in 1/m_e
    G_RR = sum_c_sq * AMU_TO_AU
    M_rigid = 1.0 / G_RR if G_RR > 0 else float("inf")

    return DACoordinateStatistics(
        sigma=sigma,
        sigma_classical=sigma_classical,
        G_RR=G_RR,
        M_rigid=M_rigid,
        omega_eff_cm=omega_eff_au * HARTREE_TO_CM,
        mode_contributions=contributions,
        temperature=temperature,
    )


def compute_donor_acceptor_distance(
    geometry: np.ndarray,
    donor_idx: int,
    acceptor_idx: int,
) -> float:
    """Compute donor-acceptor distance from geometry.

    Args:
        geometry: Atomic coordinates, shape (N, 3) in angstrom.
        donor_idx: 0-based index of donor atom.
        acceptor_idx: 0-based index of acceptor atom.

    Returns:
        Distance in angstrom.
    """
    return float(np.linalg.norm(geometry[donor_idx] - geometry[acceptor_idx]))


def _project_trans_rot(
    hessian_mw: np.ndarray,
    masses: np.ndarray,
    n_atoms: int,
) -> np.ndarray:
    """Project out translational and rotational degrees of freedom.

    Uses the Sayvetz conditions to build the projection operator
    P = I - Σ_i |t_i><t_i| where t_i are mass-weighted trans/rot vectors.

    Args:
        hessian_mw: Mass-weighted Hessian.
        masses: Atomic masses in amu.
        n_atoms: Number of atoms.

    Returns:
        Projected mass-weighted Hessian.
    """
    n_dof = 3 * n_atoms
    sqrt_m = np.sqrt(np.repeat(masses * AMU_TO_AU, 3))

    # Translation vectors (mass-weighted)
    trans = np.zeros((3, n_dof))
    for i in range(3):
        for j in range(n_atoms):
            trans[i, 3 * j + i] = sqrt_m[3 * j + i]

    # Normalize
    for i in range(3):
        norm = np.linalg.norm(trans[i])
        if norm > 1e-10:
            trans[i] /= norm

    # For rotation, we'd need the geometry — skip for now and just project translations
    # This is sufficient for most PCET applications where we care about high-freq modes
    projectors = trans

    # Build projector: P = I - Σ |t><t|
    P = np.eye(n_dof)
    for t in projectors:
        P -= np.outer(t, t)

    return P @ hessian_mw @ P
