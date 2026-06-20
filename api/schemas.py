"""
Pydantic request/response models for the PCET Rate Engine API.
"""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    version: str


class RateRequest(BaseModel):
    V_el: float = Field(..., description="Electronic coupling in kcal/mol")
    delta_G: float = Field(..., description="Driving force in kcal/mol")
    lambda_reorg: float = Field(..., description="Reorganization energy in kcal/mol")
    omega_H: float = Field(..., description="Proton vibrational frequency in cm^-1")
    d_DA: float = Field(..., description="Donor-acceptor distance in angstrom")
    method: str = Field(
        default="vibronic_multi",
        description="Rate method: 'marcus', 'vibronic_single', or 'vibronic_multi'",
    )
    temperature: float = Field(default=298.15, description="Temperature in K")
    delta_0: float | None = Field(
        default=None, description="Explicit tunneling distance in angstrom"
    )


class RateResponse(BaseModel):
    k_H: float = Field(..., description="H-transfer rate constant in s^-1")
    k_D: float = Field(..., description="D-transfer rate constant in s^-1")
    KIE: float = Field(..., description="Kinetic isotope effect k_H/k_D")
    E_a: float = Field(..., description="Marcus activation energy in kcal/mol")
    omega_H: float = Field(..., description="H vibrational frequency in cm^-1")
    omega_D: float = Field(..., description="D vibrational frequency in cm^-1")
    method: str
    tunneling_contribution: float = Field(
        ..., description="Fraction of rate due to tunneling"
    )


class ElectrochemicalRequest(BaseModel):
    V_el: float = Field(..., description="Electronic coupling in kcal/mol")
    delta_G_base: float = Field(
        ..., description="Base reaction free energy at eta=0 in kcal/mol"
    )
    lambda_reorg: float = Field(..., description="Reorganization energy in kcal/mol")
    omega_H: float = Field(..., description="Proton vibrational frequency in cm^-1")
    d_DA: float = Field(..., description="Donor-acceptor distance in angstrom")
    overpotential: float = Field(default=0.0, description="Applied overpotential in V")
    direction: str = Field(default="anodic", description="'anodic' or 'cathodic'")
    temperature: float = Field(default=298.15, description="Temperature in K")


class ElectrochemicalResponse(BaseModel):
    k_H: float
    k_D: float
    KIE: float
    overpotential: float
    direction: str


class UncertaintyRequest(BaseModel):
    V_el: float
    V_el_err: float
    delta_G: float
    delta_G_err: float
    lambda_reorg: float
    lambda_reorg_err: float
    omega_H: float
    omega_H_err: float
    d_DA: float
    d_DA_err: float
    n_samples: int = Field(default=1000, le=100000, description="Number of Monte Carlo samples")
    seed: int | None = Field(default=None, description="Random seed")
    temperature: float = Field(default=298.15, description="Temperature in K")


class UncertaintyResponse(BaseModel):
    k_H_mean: float
    k_H_std: float
    k_H_ci: tuple[float, float]
    k_D_mean: float
    k_D_std: float
    KIE_mean: float
    KIE_std: float
    KIE_ci: tuple[float, float]
    sensitivities: dict[str, float]
    n_samples: int


class VariantInput(BaseModel):
    name: str = Field(..., description="Variant identifier (e.g., 'L546A')")
    d_DA: float = Field(..., description="Donor-acceptor distance in angstrom")
    V_el: float | None = Field(default=None, description="Override V_el for this variant")
    delta_G: float | None = Field(default=None, description="Override delta_G for this variant")
    lambda_reorg: float | None = Field(default=None, description="Override lambda for this variant")
    omega_H: float | None = Field(default=None, description="Override omega_H for this variant")


class VariantRankRequest(BaseModel):
    V_el: float = Field(..., description="Shared electronic coupling in kcal/mol")
    delta_G: float = Field(..., description="Shared driving force in kcal/mol")
    lambda_reorg: float = Field(..., description="Shared reorganization energy in kcal/mol")
    omega_H: float = Field(..., description="Shared proton frequency in cm^-1")
    variants: list[VariantInput] = Field(..., description="List of enzyme variants to rank")
    method: str = Field(default="vibronic_multi")
    temperature: float = Field(default=298.15)
    run_uq: bool = Field(default=False, description="Run Monte Carlo UQ per variant")
    reference: str | None = Field(default=None, description="Name of reference variant for rate ratio")


class VariantRankResponse(BaseModel):
    reference: str
    method: str
    temperature: float
    n_variants: int
    variants: list[dict]


class CalibrationVariantInput(BaseModel):
    name: str
    d_DA: float = Field(..., description="Donor-acceptor distance in angstrom")
    k_H_exp: float = Field(..., description="Experimental H-transfer rate in s^-1")


class CalibrateRequest(BaseModel):
    known_variants: list[CalibrationVariantInput] = Field(
        ..., description="Known variants with experimental rates (minimum 2)"
    )
    predict_variants: list[VariantInput] | None = Field(
        default=None, description="Novel variants to predict (optional)"
    )


class CalibrateResponse(BaseModel):
    slope: float = Field(..., description="log10(k_H) per angstrom")
    intercept: float = Field(..., description="log10(k_H) at reference distance")
    d0: float
    r_squared: float
    rmse_log_k: float
    rate_halving_distance: float | None
    n_calibration_variants: int
    calibration_residuals: dict
    predictions: list[dict] | None = None


class StructureRequest(BaseModel):
    donor_xyz: list[float] = Field(..., description="Donor atom [x, y, z] in angstrom")
    acceptor_xyz: list[float] = Field(..., description="Acceptor atom [x, y, z] in angstrom")
    donor_element: str = Field(default="Fe", description="Donor element symbol")
    acceptor_element: str = Field(default="C", description="Acceptor element symbol")
    bond_type: str = Field(default="C-H", description="X-H bond type: C-H, O-H, N-H, S-H")
    delta_G: float | None = Field(default=None, description="Driving force in kcal/mol (or use redox lookup)")
    donor_redox: str | None = Field(default=None, description="Donor redox couple name for lookup")
    acceptor_redox: str | None = Field(default=None, description="Acceptor redox couple name for lookup")
    cofactor_type: str | None = Field(default=None, description="Cofactor type for inner-sphere lambda")


class StructureResponse(BaseModel):
    V_el: float
    delta_G: float
    lambda_reorg: float
    omega_H: float
    d_DA: float
    R_edge: float
    lambda_outer: float
    lambda_inner: float
    method: str


class VolumeScreenKnownVariant(BaseModel):
    name: str = Field(..., description="Variant identifier")
    mutation: str | None = Field(
        default=None,
        description="Mutation string (e.g., 'L546A'). None or 'WT' for wild-type.",
    )
    k_exp: float = Field(..., description="Experimental rate constant (s⁻¹)")


class VolumeScreenRequest(BaseModel):
    known_variants: list[VolumeScreenKnownVariant] = Field(
        ..., description="2+ variants with measured rates for calibration",
    )
    screen_mutations: list[str] = Field(
        default=[],
        description="Mutations to screen (e.g., ['L546V', 'L546W', 'L754G'])",
    )
    saturation_scan: dict | None = Field(
        default=None,
        description="Saturation scan: {'position': 546, 'wt_residue': 'L'}",
    )


class VolumeScreenResponse(BaseModel):
    calibration: dict = Field(
        ..., description="Calibration results (slope, intercept, R², residuals)"
    )
    predictions: list[dict] | None = Field(
        default=None, description="Ranked predictions for screened mutations"
    )
    saturation_scan: list[dict] | None = Field(
        default=None, description="Full saturation scan results (19 mutations)"
    )


class BenchmarkSystemResponse(BaseModel):
    name: str
    description: str
    KIE_exp: float
    KIE_pred: float
    KIE_error_pct: float
    k_H_pred: float
