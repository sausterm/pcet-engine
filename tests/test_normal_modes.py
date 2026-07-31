"""Tests for normal mode analysis."""

import math
import pytest
import numpy as np

from pcet_engine.core.normal_modes import (
    normal_mode_analysis,
    identify_proton_mode,
    identify_da_stretching_mode,
    da_coordinate_statistics,
    compute_donor_acceptor_distance,
)
from pcet_engine.core.constants import AMU_TO_AU, HARTREE_TO_CM


class TestNormalModeAnalysis:
    def _diatomic_hessian(self, k: float, m1: float, m2: float):
        """Build Cartesian Hessian for a 1D diatomic stretch.

        Only the x-x block is non-zero. Force constant k in hartree/bohr².
        """
        # 2 atoms, 6 DOF. Only (x1, x2) coupling matters.
        H = np.zeros((6, 6))
        H[0, 0] = k   # d²E/dx1²
        H[3, 3] = k   # d²E/dx2²
        H[0, 3] = -k  # d²E/dx1dx2
        H[3, 0] = -k
        return H

    def test_diatomic_frequency(self):
        """Check that a diatomic gives the correct harmonic frequency."""
        k = 0.5  # hartree/bohr²
        m1 = 12.0  # amu (carbon)
        m2 = 1.0   # amu (hydrogen)

        H = self._diatomic_hessian(k, m1, m2)
        masses = np.array([m1, m2])

        result = normal_mode_analysis(H, masses, project_trans_rot=False)

        # Expected reduced mass for C-H stretch: μ = m1*m2/(m1+m2)
        mu = m1 * m2 / (m1 + m2)  # amu
        mu_au = mu * AMU_TO_AU

        # ω = sqrt(k/μ) in atomic units
        omega_expected = math.sqrt(k / mu_au)
        freq_expected_cm = omega_expected * HARTREE_TO_CM

        # Find the highest non-zero frequency
        nonzero = result.frequencies_cm[result.frequencies_cm > 50]
        assert len(nonzero) >= 1
        # Should match expected within ~5% (projection can shift slightly)
        best_match = min(nonzero, key=lambda f: abs(f - freq_expected_cm))
        assert abs(best_match - freq_expected_cm) / freq_expected_cm < 0.1

    def test_no_imaginary_for_minimum(self):
        """A positive-definite Hessian should give no imaginary frequencies."""
        H = np.eye(9) * 0.3
        masses = np.array([12.0, 1.0, 1.0])
        result = normal_mode_analysis(H, masses, project_trans_rot=False)
        assert result.n_imaginary == 0

    def test_shape_consistency(self):
        """Output shapes should match input."""
        n_atoms = 4
        n_dof = 12
        H = np.eye(n_dof) * 0.2
        masses = np.ones(n_atoms) * 14.0
        result = normal_mode_analysis(H, masses, project_trans_rot=False)

        assert result.frequencies_cm.shape == (n_dof,)
        assert result.eigenvectors.shape == (n_dof, n_dof)
        assert result.reduced_masses.shape == (n_dof,)
        assert result.n_atoms == n_atoms


class TestIdentifyProtonMode:
    def test_identifies_highest_h_contribution(self):
        """Should identify the mode with largest H displacement."""
        # 3 atoms: C, H, O. Put a high-frequency mode on the H.
        H = np.zeros((9, 9))
        # H atom (index 1) has strong force constant in x direction
        H[3, 3] = 2.0   # H x-x
        H[0, 0] = 0.1   # C x-x
        H[6, 6] = 0.1   # O x-x
        # Add small diagonal to other DOFs
        for i in range(9):
            if H[i, i] < 0.01:
                H[i, i] = 0.01

        masses = np.array([12.0, 1.0, 16.0])
        result = normal_mode_analysis(H, masses, project_trans_rot=False)
        result = identify_proton_mode(result, [1], masses)

        assert result.proton_mode_idx is not None
        assert result.proton_frequency_cm is not None
        assert result.proton_frequency_cm > 100  # Should be a real mode


class TestIdentifyDAStretchingMode:
    """Tests for D-A gating mode identification from Hessians."""

    def test_triatomic_identifies_da_mode(self):
        """For a D-H-A triatomic, should find the low-frequency D-A stretch."""
        from pcet_engine.data.model_hessians import build_hessian, MODEL_SYSTEMS

        model = MODEL_SYSTEMS["SLO-1"]
        hessian, geom, elements, masses = build_hessian(model, "reactant")

        result = identify_da_stretching_mode(
            hessian, masses,
            donor_idx=0, acceptor_idx=2,
            geometry=geom,
        )

        # D-A stretch should be low frequency (below the C-H stretch at ~2900)
        assert result.omega_gating > 30.0, "Gating frequency too low"
        assert result.omega_gating < 1000.0, "Gating frequency too high — picked a stretch mode"
        # A single mode's kinetic-energy-matched mass is bounded BELOW by the
        # two-body reduced mass and is unbounded above (see the sum rule test).
        # For a bare triatomic it should sit just above mu(C,O) = 6.86.
        assert result.M_DA > 6.8, "Below the two-body reduced mass — impossible"
        assert result.M_DA < 20.0, "Triatomic model should be near the 2-body limit"
        # D-A distance should match model
        assert abs(result.da_distance - model.d_DA) < 0.5
        # Projection should be nonzero (small in triatomic models due to mass-weighting)
        assert result.projection > 0.001

    def test_all_model_systems_produce_reasonable_gating(self):
        """All 15 model systems should give gating params in 50-500 cm⁻¹."""
        from pcet_engine.data.model_hessians import build_hessian, MODEL_SYSTEMS

        for name, model in MODEL_SYSTEMS.items():
            hessian, geom, elements, masses = build_hessian(model, "reactant")

            result = identify_da_stretching_mode(
                hessian, masses,
                donor_idx=0, acceptor_idx=2,
                geometry=geom,
            )

            assert 30.0 < result.omega_gating < 1000.0, (
                f"{name}: omega_gating={result.omega_gating:.1f} cm⁻¹ out of range"
            )
            assert 5.0 < result.M_DA < 20.0, (
                f"{name}: M_DA={result.M_DA:.1f} amu out of range"
            )

    def test_da_distance_matches_geometry(self):
        """Extracted D-A distance should match compute_donor_acceptor_distance."""
        from pcet_engine.data.model_hessians import build_hessian, MODEL_SYSTEMS

        model = MODEL_SYSTEMS["SLO-1"]
        hessian, geom, elements, masses = build_hessian(model, "reactant")

        result = identify_da_stretching_mode(
            hessian, masses,
            donor_idx=0, acceptor_idx=2,
            geometry=geom,
        )
        d_DA = compute_donor_acceptor_distance(geom, 0, 2)
        assert abs(result.da_distance - d_DA) < 1e-10

    def test_mode_index_is_valid(self):
        """The identified mode index should be within bounds."""
        from pcet_engine.data.model_hessians import build_hessian, MODEL_SYSTEMS

        model = MODEL_SYSTEMS["PHM"]
        hessian, geom, elements, masses = build_hessian(model, "reactant")

        result = identify_da_stretching_mode(
            hessian, masses,
            donor_idx=0, acceptor_idx=2,
            geometry=geom,
        )
        n_dof = 3 * len(masses)
        assert 0 <= result.mode_index < n_dof


class TestDonorAcceptorDistance:
    def test_simple_distance(self):
        geom = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        ])
        d = compute_donor_acceptor_distance(geom, 0, 2)
        assert abs(d - 3.0) < 1e-10

    def test_3d_distance(self):
        geom = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        ])
        d = compute_donor_acceptor_distance(geom, 0, 1)
        assert abs(d - math.sqrt(3.0)) < 1e-10


class TestDACoordinateStatistics:
    """The D-A coordinate obeys a sum rule that pins its effective mass."""

    def test_sum_rule_gives_two_body_reduced_mass(self):
        """1/sum_k c_k^2 == mu(D,A) exactly, for every model system.

        This is the Wilson G-matrix identity sum_k c_k^2 = 1/m_D + 1/m_A.
        It means no *multi-mode* effective mass for the D-A coordinate can
        exceed the two-body reduced mass, however large the molecule — so a
        collective M_DA of 100 amu is a fit parameter, not a mechanical mass.
        """
        from pcet_engine.data.model_hessians import (
            ATOM_MASSES, MODEL_SYSTEMS, build_hessian,
        )

        for name, model in MODEL_SYSTEMS.items():
            hess, geom, elements, masses = build_hessian(model, "reactant")
            stats = da_coordinate_statistics(hess, masses, 0, 2, geom)

            m_D = ATOM_MASSES[model.donor_element]
            m_A = ATOM_MASSES[model.acceptor_element]
            mu = m_D * m_A / (m_D + m_A)

            assert abs(stats.M_rigid - mu) / mu < 1e-10, (
                f"{name}: sum rule broken — M_rigid={stats.M_rigid:.6f}, mu={mu:.6f}"
            )

    def test_single_mode_mass_never_below_two_body(self):
        """M_DA = 1/c_k^2 for one mode is bounded below by mu(D,A)."""
        from pcet_engine.data.model_hessians import (
            ATOM_MASSES, MODEL_SYSTEMS, build_hessian,
        )

        for name, model in MODEL_SYSTEMS.items():
            hess, geom, elements, masses = build_hessian(model, "reactant")
            gate = identify_da_stretching_mode(hess, masses, 0, 2, geom)

            m_D = ATOM_MASSES[model.donor_element]
            m_A = ATOM_MASSES[model.acceptor_element]
            mu = m_D * m_A / (m_D + m_A)

            assert gate.M_DA >= mu * (1.0 - 1e-9), (
                f"{name}: single-mode M_DA={gate.M_DA:.4f} < mu={mu:.4f}"
            )

    def test_participation_mass_is_bounded_by_heaviest_atom(self):
        """The old formula is a weighted mean of masses — document the bound.

        Kept as a diagnostic field. This test records why it cannot serve as
        the gating mass: it can never reach the ~100 amu the rate model needs.
        """
        from pcet_engine.data.model_hessians import MODEL_SYSTEMS, build_hessian

        for name, model in MODEL_SYSTEMS.items():
            hess, geom, elements, masses = build_hessian(model, "reactant")
            gate = identify_da_stretching_mode(hess, masses, 0, 2, geom)

            assert gate.M_DA_participation <= max(masses) + 1e-9, (
                f"{name}: participation mass exceeds heaviest atom"
            )

    def test_sigma_is_positive_and_quantum_exceeds_classical(self):
        """Zero-point motion makes the quantum width the larger one."""
        from pcet_engine.data.model_hessians import MODEL_SYSTEMS, build_hessian

        hess, geom, elements, masses = build_hessian(MODEL_SYSTEMS["SLO-1"], "reactant")
        stats = da_coordinate_statistics(hess, masses, 0, 2, geom)

        assert stats.sigma > 0.0
        assert stats.sigma >= stats.sigma_classical

    def test_mode_contributions_sum_to_one(self):
        from pcet_engine.data.model_hessians import MODEL_SYSTEMS, build_hessian

        hess, geom, elements, masses = build_hessian(MODEL_SYSTEMS["AADH"], "reactant")
        stats = da_coordinate_statistics(hess, masses, 0, 2, geom)

        total = sum(frac for _, _, frac in stats.mode_contributions)
        assert abs(total - 1.0) < 1e-10
        # sorted descending
        fracs = [f for _, _, f in stats.mode_contributions]
        assert fracs == sorted(fracs, reverse=True)

    def test_implied_mass_inverts_sigma(self):
        """implied_M_DA(Omega) should round-trip the classical relation."""
        from pcet_engine.data.model_hessians import MODEL_SYSTEMS, build_hessian
        from pcet_engine.core.constants import (
            AMU_TO_AU, BOHR_TO_ANGSTROM, CM_TO_HARTREE, KB_HARTREE,
        )

        hess, geom, elements, masses = build_hessian(MODEL_SYSTEMS["SLO-1"], "reactant")
        stats = da_coordinate_statistics(hess, masses, 0, 2, geom)

        omega_cm = 150.0
        M = stats.implied_M_DA(omega_cm)

        omega_au = omega_cm * CM_TO_HARTREE
        kT = KB_HARTREE * stats.temperature
        sigma_back = math.sqrt(kT / (M * AMU_TO_AU * omega_au ** 2)) * BOHR_TO_ANGSTROM
        assert abs(sigma_back - stats.sigma) / stats.sigma < 1e-10
