# api/main.py
from __future__ import annotations
import os
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import pandas as pd

from fusion_console import (
    load_predictions_global,
    load_any_csv,
    merge_observed_meteo,
    score_batch,
    enrich_context,
    select_rows,
    narrative_block,
    make_importances_from_weights,
)

# --------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------
PRED_PATH = os.getenv("PRED_PATH", "./Hybrid_LSTM_RF_global.csv")
OBS_PATH = os.getenv("OBS_PATH", "./PRSA_Data_Aotizhongxin_20130301-20170228.csv")

app = FastAPI(title="Fusion API", version="1.0.0")

# CORS para tu React
origins = [
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:5174",
    "http://localhost:5174",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

# --------------------------------------------------------------
# MODELOS Pydantic
# --------------------------------------------------------------


class Importance(BaseModel):
    # <- aquí está el cambio que te pedía
    feature: str
    importance: float


class FusionMeta(BaseModel):
    station: str
    rows: int
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    importances: Optional[List[Importance]] = None


class Counterfactual(BaseModel):
    dominante: str
    actual: float
    objetivo: float
    disminuir: float
    unidad: str


class Slopes(BaseModel):
    s3: Optional[float] = None
    s6: Optional[float] = None
    s12: Optional[float] = None


class FusionRow(BaseModel):
    datetime: Optional[str] = None
    station: Optional[str] = None
    PM25: Optional[float] = None
    PM10: Optional[float] = None
    SO2: Optional[float] = None
    NO2: Optional[float] = None
    O3: Optional[float] = None
    CO: Optional[float] = None

    temp_C: Optional[float] = None
    wind_ms: Optional[float] = None
    rh_pct: Optional[float] = None
    pressure_hPa: Optional[float] = None
    rain_mm: Optional[float] = None

    risk_index: Optional[float] = None
    risk_label: Optional[str] = None
    confidence: Optional[float] = None
    disp_mult: Optional[float] = None
    fuzzy_low: Optional[float] = None
    fuzzy_med: Optional[float] = None
    fuzzy_high: Optional[float] = None

    contrib_pct: Optional[Dict[str, float]] = None
    slopes: Optional[Slopes] = None
    p_ex: Optional[float] = None
    counterfactual: Optional[Counterfactual] = None
    recommendation: Optional[str] = None
    who: Optional[List[str]] = None


class FusionResponse(BaseModel):
    meta: FusionMeta
    rows: List[FusionRow]
    narrative: List[str]


# --------------------------------------------------------------
# Carga de datos al arrancar
# --------------------------------------------------------------
print("🔧 [startup] Cargando predicciones y observado…")
base_df = load_predictions_global(PRED_PATH)

if os.path.exists(OBS_PATH):
    obs_df = load_any_csv(OBS_PATH)
    base_df = merge_observed_meteo(base_df, obs_df, overwrite=False)

# calculamos todo una sola vez
scored_df = score_batch(base_df)
enriched_df = enrich_context(scored_df, risk_th=0.6)


# --------------------------------------------------------------
# ENDPOINTS
# --------------------------------------------------------------
@app.get("/ping")
def ping():
    return {"ok": True}


@app.get("/fusion", response_model=FusionResponse)
def fusion(
    station: str = Query(..., description="Nombre de estación (filtro contains, case-insensitive)"),
    topk: int = Query(12, ge=1, le=500),
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    who: int = 0,
    extras: int = 0,
):
    """
    Devuelve las filas calculadas + narrativa, a partir del DataFrame ya precalculado.
    """
    # 1. filtramos por estación y topk
    sub = select_rows(enriched_df, topk=topk, station_filter=station)

    # 2. si piden rango de fechas, lo aplicamos (después de select_rows)
    if date_from:
        sub = sub[sub["datetime"] >= pd.to_datetime(date_from)]
    if date_to:
        sub = sub[sub["datetime"] <= pd.to_datetime(date_to)]

    sub = sub.reset_index(drop=True)

    # 3. narrativa
    narr = narrative_block(sub.to_dict("records"), who=bool(who), risk_th=0.6)

    # 4. meta
    if len(sub) > 0:
        df = sub.sort_values("datetime")
        dfrom = df["datetime"].iloc[0].isoformat()
        dto = df["datetime"].iloc[-1].isoformat()
    else:
        dfrom = None
        dto = None

    importances = None
    if extras:
        # hacemos importancias a partir de los pesos
        imps = make_importances_from_weights()
        importances = [Importance(**imp) for imp in imps]

    meta = FusionMeta(
        station=station,
        rows=len(sub),
        date_from=dfrom,
        date_to=dto,
        importances=importances,
    )

    # 5. convertimos cada fila en FusionRow
    rows: List[FusionRow] = []
    for _, r in sub.iterrows():
        # contrib
        contrib = r.get("_contrib", None)
        slopes = r.get("_context", {})

        cf = None
        # el mismo cálculo que en narrative_block
        from fusion_console import counterfactual_reduction

        cf_raw = counterfactual_reduction(r, risk_th=0.6)
        if cf_raw:
            cf = Counterfactual(**cf_raw)

        who_list = []
        if who:
            from fusion_console import who_compare

            for pol in ["PM25", "PM10", "NO2", "SO2", "O3", "CO"]:
                val = r.get(pol, None)
                txt = who_compare(pol, val)
                if txt:
                    who_list.append(txt)

        rows.append(
            FusionRow(
                datetime=str(r["datetime"]) if pd.notna(r["datetime"]) else None,
                station=r.get("station"),
                PM25=r.get("PM25"),
                PM10=r.get("PM10"),
                SO2=r.get("SO2"),
                NO2=r.get("NO2"),
                O3=r.get("O3"),
                CO=r.get("CO"),
                temp_C=r.get("temp_C"),
                wind_ms=r.get("wind_ms"),
                rh_pct=r.get("rh_pct"),
                pressure_hPa=r.get("pressure_hPa"),
                rain_mm=r.get("rain_mm"),
                risk_index=r.get("risk_index"),
                risk_label=r.get("risk_label"),
                confidence=r.get("confidence"),
                disp_mult=r.get("disp_mult"),
                fuzzy_low=r.get("fuzzy_low"),
                fuzzy_med=r.get("fuzzy_med"),
                fuzzy_high=r.get("fuzzy_high"),
                contrib_pct=contrib if contrib else None,
                slopes=Slopes(
                    s3=slopes.get("slope3"),
                    s6=slopes.get("slope6"),
                    s12=slopes.get("slope12"),
                ),
                p_ex=r.get("_p_ex"),
                counterfactual=cf,
                recommendation=None,  # ya la tienes en la narrativa
                who=who_list if who_list else None,
            )
        )

    return FusionResponse(meta=meta, rows=rows, narrative=narr)
