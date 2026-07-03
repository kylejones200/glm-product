"""FastAPI app for GLM product analysis."""

from __future__ import annotations

from glm_product.api.routers.glm_product import create_router

try:
    from fastapi import FastAPI
except ImportError:  # pragma: no cover
    FastAPI = None


def create_app():
    if FastAPI is None:
        raise ImportError("Install glm-product[serve] to run the API.")
    app = FastAPI(title="GLM Product API", version="0.1.0")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    app.include_router(create_router())
    return app


def serve() -> None:
    import uvicorn

    uvicorn.run(create_app(), host="0.0.0.0", port=8060)


if __name__ == "__main__":
    serve()
