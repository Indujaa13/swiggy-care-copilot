"""Part F: FastAPI service for the Swiggy Care Copilot (localhost only).

Start:  uvicorn app:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import json
from typing import Literal, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import MODEL_VERSION, RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket

app = FastAPI(title="Swiggy Care Copilot", version="1.0.0",
              description="Refund-risk scoring, ticket triage and a policy-grounded care agent (synthetic data).")
SESSIONS: dict[str, Memory] = {}


class Order(BaseModel):
    """A cleaned order: every column of data/processed/orders_clean.csv except refund_requested."""
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(pattern=r"^C\d{4}$")
    order_date: str = Field(pattern=r"^(\d{4}-\d{2}-\d{2}|\d{2}-\d{2}-\d{4})$", description="YYYY-MM-DD or DD-MM-YYYY")
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1, le=50)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(gt=0, le=50)
    promised_eta_min: int = Field(gt=0, le=300)
    actual_delivery_min: int = Field(gt=0, le=1000)
    restaurant_rating: float = Field(ge=1, le=5)
    customer_age: float = Field(ge=10, le=100)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0)
    is_high_value_order: Optional[bool] = None


class RiskOut(BaseModel):
    order_id: str
    risk_probability: float
    risk_threshold: float
    is_high_risk: bool
    model_version: str


class TriageIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class TriageOut(BaseModel):
    category: str
    confidence: float


class AskIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(max_length=2000)
    session_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")


class AskOut(BaseModel):
    session_id: str
    answer: str
    tools_called: list[str]
    trace: list[dict]


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"error": "internal error", "detail": type(exc).__name__})


@app.get("/health")
def health():
    load_model(MODEL_VERSION)
    return {"status": "ok", "model_version": MODEL_VERSION, "risk_threshold": RISK_THRESHOLD}


@app.post("/predict-risk", response_model=RiskOut)
def predict_risk(order: Order):
    row = order.model_dump()
    if row["is_high_value_order"] is None:
        row.pop("is_high_value_order")
    p = predict_one(row)
    return RiskOut(order_id=order.order_id, risk_probability=round(p, 6), risk_threshold=RISK_THRESHOLD,
                   is_high_risk=p >= RISK_THRESHOLD, model_version=MODEL_VERSION)


@app.post("/triage", response_model=TriageOut)
def triage(body: TriageIn):
    category, confidence = classify_ticket(body.text)
    return TriageOut(category=category, confidence=round(confidence, 4))


@app.post("/ask", response_model=AskOut)
def ask(body: AskIn):
    memory = SESSIONS.setdefault(body.session_id, Memory())
    r = run_agent(body.message, memory)
    trace = json.loads(json.dumps(r["trace"], default=str))
    return AskOut(session_id=body.session_id, answer=r["answer"], tools_called=r["tools_called"], trace=trace)
