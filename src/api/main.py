r"""RESQ-X API (FastAPI). Serves the real simulator and decision engine to the Next.js frontend.

Run (PowerShell, from the resqx folder):
    .\.venv\Scripts\Activate.ps1
    uvicorn src.api.main:app --host 127.0.0.1 --port 8000

Interactive API docs: http://127.0.0.1:8000/docs

Endpoints
    GET  /api/health                 liveness
    GET  /api/meta                   scenarios, policies, hospitals, bases, map centre, disclaimer
    GET  /api/roads                  main Bengaluru roads as GeoJSON (offline map background)
    POST /api/simulate               run one scenario x seed x policy; returns tracks, calls, decisions, metrics
    POST /api/compare                run two policies on the same seed; returns both summaries + differences
    GET  /api/results                saved experiment tables (Stage 2 model, Stage 3 comparison)
    GET  /api/figures/{name}.png     saved figures

Local use only: binds to 127.0.0.1, CORS limited to the local frontend.
"""
import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from src.api.service import POLICIES, SimService

service = SimService()
app = FastAPI(title="RESQ-X API", version="1.0",
              description="Simulation-based, risk-aware ambulance and hospital dispatch decision support (research prototype).")
origins = os.environ.get("RESQX_CORS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

PolicyId = Literal["P1_nearest", "P2_myopic_eta", "P3_expected_only", "P4_resqx", "P5_oracle"]
assert set(PolicyId.__args__) == set(POLICIES)


class SimRequest(BaseModel):
    scenario: str = Field("S1_normal", description="scenario id from /api/meta")
    seed: int = Field(1, ge=1, le=10000)
    policy: PolicyId = "P4_resqx"

    @field_validator("scenario")
    @classmethod
    def known_scenario(cls, v):
        if v not in service.scenarios:
            raise ValueError(f"unknown scenario; options: {list(service.scenarios)}")
        return v


class CompareRequest(BaseModel):
    scenario: str = "S3_overload"
    seed: int = Field(1, ge=1, le=10000)
    policy_a: PolicyId = "P1_nearest"
    policy_b: PolicyId = "P4_resqx"

    @field_validator("scenario")
    @classmethod
    def known_scenario(cls, v):
        if v not in service.scenarios:
            raise ValueError(f"unknown scenario; options: {list(service.scenarios)}")
        return v


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/meta")
def meta():
    return service.meta()


@app.get("/api/roads")
def roads():
    return service.roads()


@app.post("/api/simulate")
def simulate(req: SimRequest):
    return service.simulate(req.scenario, req.seed, req.policy)


COMPARE_KEYS = ["calls", "unreached", "resp_mean", "resp_p90", "crit_resp_mean", "handover_mean", "handover_p95",
                "hosp_wait_mean", "unserved_pct", "coverage_pct", "regret_mean", "differs_from_nearest_pct",
                "low_confidence_pct", "decision_ms_mean"]


@app.post("/api/compare")
def compare(req: CompareRequest):
    a = service.simulate(req.scenario, req.seed, req.policy_a)["summary"]
    b = service.simulate(req.scenario, req.seed, req.policy_b)["summary"]
    rows = []
    for k in COMPARE_KEYS:
        va, vb = a.get(k), b.get(k)
        rows.append({"metric": k, "a": va, "b": vb, "diff": (vb - va) if va is not None and vb is not None else None})
    return {"scenario": req.scenario, "seed": req.seed, "policy_a": req.policy_a, "policy_b": req.policy_b, "rows": rows}


@app.get("/api/results")
def results():
    return service.results()


@app.get("/api/figures/{name}")
def figure(name: str):
    p = service.figure_path(name)
    if p is None:
        raise HTTPException(404, "figure not found")
    return FileResponse(p, media_type="image/png")
