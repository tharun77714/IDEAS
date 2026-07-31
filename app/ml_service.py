from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np


@lru_cache(maxsize=32)
def _load_artifact_file(path: str) -> dict[str, Any]:
    """Load each saved model once per API process."""
    return joblib.load(path)


def available_models(models_dir: str | Path) -> list[dict[str, Any]]:
    results = []
    for path in sorted(Path(models_dir).glob("*.joblib")):
        artifact = _load_artifact_file(str(path.resolve()))
        results.append(
            {
                "name": artifact["name"],
                "task": artifact["task"],
                "target": artifact["target"],
                "description": artifact["description"],
                "features": artifact["features"],
                "metrics": artifact["metrics"],
            }
        )
    return results


def load_artifact(models_dir: str | Path, model_name: str) -> dict[str, Any]:
    path = Path(models_dir) / f"{model_name}.joblib"
    if not path.exists():
        names = [model["name"] for model in available_models(models_dir)]
        raise ValueError(f"Unknown model '{model_name}'. Available models: {names}")
    return _load_artifact_file(str(path.resolve()))


def _feature_row(artifact: dict[str, Any], supplied: dict[str, Any]) -> np.ndarray:
    missing = [feature for feature in artifact["features"] if feature not in supplied]
    if missing:
        raise ValueError(f"Missing required features: {missing}")
    values = []
    invalid = []
    for feature in artifact["features"]:
        try:
            value = float(supplied[feature])
            if not np.isfinite(value):
                raise ValueError
            values.append(value)
        except (TypeError, ValueError):
            invalid.append(feature)
    if invalid:
        raise ValueError(f"These features must be finite numbers: {invalid}")
    return np.asarray([values], dtype=np.float32)


def predict(artifact: dict[str, Any], supplied: dict[str, Any]) -> dict[str, Any]:
    row = _feature_row(artifact, supplied)
    estimator = artifact["estimator"]
    response: dict[str, Any] = {
        "model": artifact["name"],
        "algorithm": artifact["algorithm"],
        "task": artifact["task"],
        "target": artifact["target"],
    }
    if artifact["task"] == "regression":
        prediction = float(estimator.predict(row)[0])
        if artifact.get("clip"):
            prediction = float(np.clip(prediction, artifact["clip"][0], artifact["clip"][1]))
        response.update(
            {
                "prediction": round(prediction, artifact.get("round_digits", 3)),
                "unit": artifact.get("unit"),
            }
        )
    else:
        probability = float(estimator.predict_proba(row)[0, 1])
        threshold = float(artifact["threshold"])
        response.update(
            {
                "prediction": (
                    artifact["positive_label"]
                    if probability >= threshold
                    else artifact["negative_label"]
                ),
                "positive_probability": round(probability, 6),
                "negative_probability": round(1.0 - probability, 6),
                "threshold": threshold,
            }
        )
    response["main_model_drivers"] = artifact["feature_importance"][:5]
    response["synthetic_data_notice"] = (
        "This prediction demonstrates patterns learned from synthetic education data. "
        "It is not a real-world high-stakes academic decision."
    )
    return response
