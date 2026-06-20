"""
FastAPI REST API for the PCET Rate Theory Engine.

Endpoints:
    GET  /health              -- Health check
    GET  /v1/benchmarks       -- Benchmark enzyme systems and KIE results
    POST /v1/rate/parameters  -- Compute rate from explicit parameters
    POST /v1/rate/electrochemical -- Electrochemical PCET rate
    POST /v1/rate/uncertainty -- Monte Carlo uncertainty quantification
"""

import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import Response

from pcet_engine.api.middleware import AuthRateLimitMiddleware
from pcet_engine.core.rate_engine import PCETRateEngine
from pcet_engine.core.uncertainty import propagate_uncertainty
from pcet_engine.core.variant_ranker import VariantRanker
from pcet_engine.core.system_calibrator import SystemCalibrator
from pcet_engine.core.structure_to_params import StructureToParams
from pcet_engine.core.volume_calibrator import VolumeCalibrator
from pcet_engine.benchmarks.systems import BENCHMARK_SYSTEMS

from pcet_engine.api.schemas import (
    HealthResponse,
    RateRequest,
    RateResponse,
    ElectrochemicalRequest,
    ElectrochemicalResponse,
    UncertaintyRequest,
    UncertaintyResponse,
    BenchmarkSystemResponse,
    VariantRankRequest,
    VariantRankResponse,
    CalibrateRequest,
    CalibrateResponse,
    StructureRequest,
    StructureResponse,
    VolumeScreenRequest,
    VolumeScreenResponse,
)

app = FastAPI(
    title="PCET Rate Engine API",
    version="0.1.0",
    description="Proton-Coupled Electron Transfer rate prediction from Marcus theory + vibronic tunneling",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://omnisciences.io", "https://www.omnisciences.io", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Auth + rate limiting
app.add_middleware(AuthRateLimitMiddleware)

# Billing routes (self-service signup, upgrade, usage, webhook)
try:
    from omnisciences.billing.signup import router as signup_router, init_signup
    from omnisciences.billing.webhook import router as webhook_router, init_webhook
    from omnisciences.billing.api_keys import KeyStore

    _key_store = KeyStore()
    init_signup(_key_store)
    init_webhook(_key_store)
    app.include_router(signup_router)
    app.include_router(webhook_router)
except Exception:
    pass  # Billing not available in this deployment


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response: Response = await call_next(request)
    elapsed = time.perf_counter() - start
    response.headers["X-Process-Time"] = f"{elapsed:.6f}"
    return response


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", version="0.1.0")


@app.get("/v1/benchmarks", response_model=list[BenchmarkSystemResponse])
def benchmarks():
    engine = PCETRateEngine()
    results = []
    for name, sys in BENCHMARK_SYSTEMS.items():
        result = engine.compute_rate(
            V_el=sys.V_el,
            delta_G=sys.delta_G,
            lambda_reorg=sys.lambda_reorg,
            omega_H=sys.omega_H,
            d_DA=sys.d_DA,
            Omega_gating=sys.Omega_gating,
            M_DA=sys.M_DA,
            r_DH=sys.r_DH,
            r_AH=sys.r_AH,
            delta_0=sys.delta_0,
        )
        kie_error_pct = abs(result.KIE - sys.KIE_exp) / sys.KIE_exp * 100.0
        results.append(
            BenchmarkSystemResponse(
                name=name,
                description=sys.description,
                KIE_exp=sys.KIE_exp,
                KIE_pred=round(result.KIE, 2),
                KIE_error_pct=round(kie_error_pct, 2),
                k_H_pred=result.k_H,
            )
        )
    return results


@app.post("/v1/rate/parameters", response_model=RateResponse)
def compute_rate(req: RateRequest):
    valid_methods = {"marcus", "vibronic_single", "vibronic_multi"}
    if req.method not in valid_methods:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid method '{req.method}'. Must be one of {sorted(valid_methods)}.",
        )
    engine = PCETRateEngine(temperature=req.temperature)
    result = engine.compute_rate(
        V_el=req.V_el,
        delta_G=req.delta_G,
        lambda_reorg=req.lambda_reorg,
        omega_H=req.omega_H,
        d_DA=req.d_DA,
        method=req.method,
        delta_0=req.delta_0,
    )
    return RateResponse(
        k_H=result.k_H,
        k_D=result.k_D,
        KIE=result.KIE,
        E_a=result.E_a,
        omega_H=result.omega_H,
        omega_D=result.omega_D,
        method=result.method,
        tunneling_contribution=result.tunneling_contribution,
    )


@app.post("/v1/rate/electrochemical", response_model=ElectrochemicalResponse)
def compute_electrochemical(req: ElectrochemicalRequest):
    engine = PCETRateEngine(temperature=req.temperature)
    echem = engine.compute_rate_electrochemical(
        V_el=req.V_el,
        delta_G_base=req.delta_G_base,
        lambda_reorg=req.lambda_reorg,
        omega_H=req.omega_H,
        d_DA=req.d_DA,
        overpotential=req.overpotential,
        direction=req.direction,
    )
    return ElectrochemicalResponse(
        k_H=echem.k_H,
        k_D=echem.k_D,
        KIE=echem.KIE,
        overpotential=echem.overpotential,
        direction=echem.direction,
    )


@app.post("/v1/rate/uncertainty", response_model=UncertaintyResponse)
def compute_uncertainty(req: UncertaintyRequest):
    result = propagate_uncertainty(
        V_el=req.V_el,
        V_el_err=req.V_el_err,
        delta_G=req.delta_G,
        delta_G_err=req.delta_G_err,
        lambda_reorg=req.lambda_reorg,
        lambda_reorg_err=req.lambda_reorg_err,
        omega_H=req.omega_H,
        omega_H_err=req.omega_H_err,
        d_DA=req.d_DA,
        d_DA_err=req.d_DA_err,
        n_samples=req.n_samples,
        temperature=req.temperature,
        seed=req.seed,
    )
    return UncertaintyResponse(
        k_H_mean=result.k_H_mean,
        k_H_std=result.k_H_std,
        k_H_ci=result.k_H_ci,
        k_D_mean=result.k_D_mean,
        k_D_std=result.k_D_std,
        KIE_mean=result.KIE_mean,
        KIE_std=result.KIE_std,
        KIE_ci=result.KIE_ci,
        sensitivities=result.sensitivities,
        n_samples=result.n_samples,
    )


@app.post("/v1/rank", response_model=VariantRankResponse)
def rank_variants(req: VariantRankRequest):
    """Rank enzyme variants by predicted PCET rate."""
    ranker = VariantRanker(
        V_el=req.V_el,
        delta_G=req.delta_G,
        lambda_reorg=req.lambda_reorg,
        omega_H=req.omega_H,
        method=req.method,
        temperature=req.temperature,
    )
    variants = [v.model_dump(exclude_none=True) for v in req.variants]
    result = ranker.rank(
        variants, reference=req.reference, run_uq=req.run_uq,
    )
    return VariantRankResponse(**result.to_dict())


@app.post("/v1/calibrate", response_model=CalibrateResponse)
def calibrate_system(req: CalibrateRequest):
    """Calibrate coupling parameters to a specific enzyme system.

    Provide 2+ variants with known rates. Optionally predict novel variants.
    """
    if len(req.known_variants) < 2:
        raise HTTPException(400, "Need at least 2 known variants")

    cal = SystemCalibrator()
    known = [v.model_dump() for v in req.known_variants]
    result = cal.calibrate_empirical(known)

    predictions = None
    if req.predict_variants:
        predict = [v.model_dump(exclude_none=True) for v in req.predict_variants]
        predictions = result.predict_variants(predict)

    d = result.to_dict()
    return CalibrateResponse(
        slope=d["slope"],
        intercept=d["intercept"],
        d0=d["d0"],
        r_squared=d["r_squared"],
        rmse_log_k=d["rmse_log_k"],
        rate_halving_distance=d["rate_halving_distance"],
        n_calibration_variants=d["n_variants"],
        calibration_residuals=d["residuals"],
        predictions=predictions,
    )


@app.post("/v1/rate/from-structure", response_model=StructureResponse)
def rate_from_structure(req: StructureRequest):
    """Extract PCET parameters from atomic coordinates.

    Uses empirical correlations (Moser-Dutton, Marcus continuum, bond-type
    lookup) to estimate parameters from structure alone — no QM required.
    """
    s2p = StructureToParams(
        lambda_inner=req.cofactor_type or "protein",
    )
    params = s2p.from_coordinates(
        donor_xyz=tuple(req.donor_xyz),
        acceptor_xyz=tuple(req.acceptor_xyz),
        donor_element=req.donor_element,
        acceptor_element=req.acceptor_element,
        bond_type=req.bond_type,
        delta_G_override=req.delta_G,
        donor_redox=req.donor_redox,
        acceptor_redox=req.acceptor_redox,
        cofactor_type=req.cofactor_type,
    )
    return StructureResponse(**params.to_dict())


@app.post("/v1/screen", response_model=VolumeScreenResponse)
def volume_screen(req: VolumeScreenRequest):
    """Screen enzyme mutations by volume-based rate prediction.

    The simplest endpoint: provide mutation names + measured rates for
    2+ known variants. Get ranked predictions for novel mutations.
    No crystal structures, no QM, no molecular parameters needed.

    Example:
        known_variants: [
            {"name": "WT", "mutation": null, "k_exp": 297.0},
            {"name": "L546A", "mutation": "L546A", "k_exp": 8.2},
            {"name": "L754A", "mutation": "L754A", "k_exp": 3.0}
        ]
        screen_mutations: ["L546V", "L546W", "L546G", "L754F"]
    """
    if len(req.known_variants) < 2:
        raise HTTPException(400, "Need at least 2 known variants for calibration")

    cal = VolumeCalibrator()
    known = [{"name": v.name, "mutation": v.mutation, "k_exp": v.k_exp}
             for v in req.known_variants]
    result = cal.calibrate(known)

    predictions = None
    if req.screen_mutations:
        predictions = result.screen(req.screen_mutations)

    sat_scan = None
    if req.saturation_scan:
        pos = req.saturation_scan.get("position")
        wt_res = req.saturation_scan.get("wt_residue")
        if pos and wt_res:
            sat_scan = result.saturation_scan(int(pos), str(wt_res))

    return VolumeScreenResponse(
        calibration=result.to_dict(),
        predictions=predictions,
        saturation_scan=sat_scan,
    )


def serve():
    import uvicorn
    uvicorn.run("pcet_engine.api.app:app", host="0.0.0.0", port=8000, reload=True)
