from __future__ import annotations

import argparse
import os
import secrets
from pathlib import Path
from typing import Annotated, Any

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from ml_service import available_models, load_artifact, predict


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODELS_DIR = PROJECT_DIR / "models"
security = HTTPBearer(auto_error=False)


def configured_models_dir() -> Path:
    return Path(os.getenv("MODELS_DIR", str(DEFAULT_MODELS_DIR))).resolve()


def configured_origins() -> list[str]:
    value = os.getenv("ALLOWED_ORIGINS", "*")
    origins = [origin.strip() for origin in value.split(",") if origin.strip()]
    return origins or ["*"]


def require_bearer_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security)],
) -> None:
    """Enable bearer authentication only when API_BEARER_TOKEN is configured."""
    expected_token = os.getenv("API_BEARER_TOKEN", "").strip()
    if not expected_token:
        return
    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not secrets.compare_digest(credentials.credentials, expected_token)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )


class PredictionRequest(BaseModel):
    model: str = Field(min_length=1, description="Saved model name from GET /models")
    features: dict[str, float] = Field(
        description="Numeric feature values required by the selected model"
    )


app = FastAPI(
    title="Student and Faculty Predictive Analytics API",
    version="3.0.0",
    description=(
        "Deploy-ready API for predictions from models trained on synthetic education data. "
        "These outputs are demonstrations, not real high-stakes academic decisions."
    ),
)

origins = configured_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=origins != ["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.get("/", tags=["Service"])
def service_info() -> dict[str, Any]:
    return {
        "service": "student-analytics-ml",
        "version": app.version,
        "documentation": "/docs",
        "health": "/health",
        "models": "/models",
        "predict": "/predict",
        "bearer_auth_enabled": bool(os.getenv("API_BEARER_TOKEN", "").strip()),
    }


@app.get("/health", tags=["Service"])
def health() -> dict[str, Any]:
    models_dir = configured_models_dir()
    return {
        "status": "ok" if models_dir.is_dir() else "degraded",
        "service": "student-analytics-ml-v3",
        "model_count": len(list(models_dir.glob("*.joblib"))),
        "bearer_auth_enabled": bool(os.getenv("API_BEARER_TOKEN", "").strip()),
    }


@app.get(
    "/models",
    tags=["Models"],
    dependencies=[Depends(require_bearer_token)],
)
def list_models() -> dict[str, Any]:
    return {"models": available_models(configured_models_dir())}


@app.post(
    "/predict",
    tags=["Predictions"],
    dependencies=[Depends(require_bearer_token)],
)
def create_prediction(request: PredictionRequest) -> dict[str, Any]:
    try:
        artifact = load_artifact(configured_models_dir(), request.model)
        return predict(artifact, request.features)
    except ValueError as error:
        message = str(error)
        code = (
            status.HTTP_404_NOT_FOUND
            if message.startswith("Unknown model")
            else status.HTTP_400_BAD_REQUEST
        )
        raise HTTPException(status_code=code, detail=message) from error


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve trained models with FastAPI.")
    parser.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
