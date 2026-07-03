"""FastAPI routes for GLM product analysis."""

from __future__ import annotations

from typing import Any

from glm_product.api import api_get_results, api_run, api_validate
from glm_product.runtime.errors import RunNotFoundError
from glm_product.runtime.paths import project_root

try:
    from fastapi import APIRouter, HTTPException
    from fastapi.responses import FileResponse, JSONResponse
    from pydantic import BaseModel, Field
except ImportError:  # pragma: no cover
    APIRouter = None


class GlmProductRequest(BaseModel):
    config_path: str | None = None
    config: dict[str, Any] | None = None
    run_id: str | None = None


def create_router(*, default_output_directory: str = "outputs/glm_product") -> APIRouter:
    if APIRouter is None:
        raise ImportError("Install symbolic-discovery[serve] for API routes.")

    router = APIRouter(prefix="/api/analyses/glm-product", tags=["glm-product"])

    @router.post("/run")
    def run_analysis(body: GlmProductRequest):
        try:
            payload = api_run(
                config_path=body.config_path,
                config_payload=body.config,
                run_id=body.run_id,
            )
            return JSONResponse(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/validate")
    def validate_analysis(body: GlmProductRequest):
        try:
            payload = api_validate(
                config_path=body.config_path,
                config_payload=body.config,
                run_id=body.run_id,
            )
            return JSONResponse(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/results/{run_id}")
    def get_results(run_id: str):
        try:
            return JSONResponse(api_get_results(run_id, output_directory=default_output_directory))
        except RunNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/report/{run_id}")
    def get_report(run_id: str):
        try:
            payload = api_get_results(run_id, output_directory=default_output_directory)
            report_path = payload["output_paths"]["report"]
            return FileResponse(report_path, media_type="text/markdown")
        except RunNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Report not found") from exc

    return router
