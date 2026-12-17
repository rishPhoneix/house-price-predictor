"""FastAPI endpoint for the predictor.

    uvicorn api:app --host 0.0.0.0 --port 8000
    open http://localhost:8000/docs for the interactive documentation
"""
import os
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from hpp.explain import explain
from hpp.modeling import predict_value
from hpp.spec import FEATURES, PRICE_UNIT, VALID, typical_range_warnings
from hpp.store import load_artifacts, model_dir


def _field(name: str):
    lo, hi = VALID[name]
    return Field(..., ge=lo, le=hi, description=f"Allowed range {lo:g} to {hi:g}")


class HouseInput(BaseModel):
    MedInc: float = _field("MedInc")
    HouseAge: float = _field("HouseAge")
    AveRooms: float = _field("AveRooms")
    AveBedrms: float = _field("AveBedrms")
    Population: float = _field("Population")
    AveOccup: float = _field("AveOccup")
    Latitude: float = _field("Latitude")
    Longitude: float = _field("Longitude")


class PredictRequest(HouseInput):
    model: str = Field("gbm", description="Model key: see GET /models")
    explain: bool = Field(False, description="Include per-feature effects")


class BatchRequest(BaseModel):
    model: str = "gbm"
    rows: list[HouseInput] = Field(..., min_length=1, max_length=1000)


state: dict = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state["art"] = load_artifacts(model_dir(), auto_train=os.environ.get("HPP_AUTO_TRAIN", "0") == "1")
    yield


app = FastAPI(title="House Price Predictor API", version="1.0", lifespan=lifespan)


def _bundle(key: str) -> dict:
    models = state["art"].models
    if not models:
        raise HTTPException(503, "No models loaded. Run `python train.py` first.")
    if key not in models:
        # fall back to the only available model when the default was requested
        if len(models) == 1:
            return next(iter(models.values()))
        raise HTTPException(404, f"Unknown model '{key}'. Available: {list(models)}")
    return models[key]


def _result(bundle: dict, values: dict) -> dict:
    p = predict_value(bundle, pd.DataFrame([values], columns=FEATURES)).iloc[0]
    out = {"model": bundle["key"],
           "predicted_value_usd": round(float(p["pred"]) * PRICE_UNIT),
           "range_usd": None, "clipped": bool(p["clipped"]), "warnings": typical_range_warnings(values)}
    if pd.notna(p["low"]):
        out["range_usd"] = {"low": round(float(p["low"]) * PRICE_UNIT), "high": round(float(p["high"]) * PRICE_UNIT),
                            "level": bundle["interval"]["level"]}
    if p["clipped"]:
        out["warnings"].append("Raw model output was outside $0 to $500,000 and was clipped.")
    return out


@app.get("/health")
def health():
    art = state.get("art")
    return {"status": "ok" if art and art.models else "no_models", "models": list(art.models) if art else []}


@app.get("/models")
def models():
    art = state["art"]
    return [{"key": k, "label": b["label"], "test_metrics": (b["metrics"] or {}).get("test"),
             "data_source": b["meta"].get("data_source")} for k, b in art.models.items()]


@app.post("/predict")
def predict(req: PredictRequest):
    bundle = _bundle(req.model)
    values = {f: getattr(req, f) for f in FEATURES}
    out = _result(bundle, values)
    if req.explain:
        if not bundle.get("background"):
            raise HTTPException(409, "Explanations need models from `python train.py`.")
        out["effects_usd"] = {r.feature: round(r.effect) for r in explain(bundle, values)["table"].itertuples()}
    return out


@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    bundle = _bundle(req.model)
    return {"model": bundle["key"],
            "predictions": [_result(bundle, r.model_dump()) for r in req.rows]}
