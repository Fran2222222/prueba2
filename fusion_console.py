#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fusion_console.py
Versión “modularizada” para que la use FastAPI.

Aquí está toda la lógica que tú corrías en consola:
- cargar CSV de PRSA
- cargar predicciones globales
- fusionar meteo observada
- calcular índice, fuzzy, contexto
- generar narrativa
"""

from __future__ import annotations
import os, math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# CONSTANTES ORIGINALES
# ---------------------------------------------------------------------
THRESHOLDS = {
    "PM25": 75.0,
    "PM10": 150.0,
    "SO2": 80.0,
    "NO2": 200.0,
    "O3": 180.0,
    "CO": 10.0,
}
WEIGHTS = {
    "PM25": 0.35,
    "PM10": 0.25,
    "NO2": 0.15,
    "SO2": 0.10,
    "O3": 0.10,
    "CO": 0.05,
}
OPTIONAL_MET = [
    "temp_C",
    "wind_ms",
    "rh_pct",
    "pressure_hPa",
    "rain_mm",
    "dewpoint_C",
    "wind_dir",
]
WHO_GUIDE = {
    "PM25_24h": 15.0,
    "PM10_24h": 45.0,
    "SO2_24h": 40.0,
    "NO2_24h": 25.0,
    "O3_8h": 100.0,
    "CO_24h": 4.0,
}
PRED_COLS = {
    "PM25": "PM25_pred",
    "PM10": "PM10_pred",
    "SO2": "SO2_pred",
    "NO2": "NO2_pred",
    "O3": "O3_pred",
    "CO": "CO_pred",
}


# ---------------------------------------------------------------------
# UTILITARIAS ORIGINALES
# ---------------------------------------------------------------------
def _clip(x, lo=0.0, hi=1.5):
    return float(np.minimum(np.maximum(x, lo), hi))


def _safe_get(row, key, default=np.nan):
    try:
        v = row.get(key, default)
    except AttributeError:
        v = row[key] if key in row else default
    if isinstance(v, str) and v.strip() == "":
        return np.nan
    return v


def _norm(value, pollutant):
    thr = THRESHOLDS[pollutant]
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return np.nan
    return _clip(value / thr)


def dispersion_multiplier(w):
    if w is None or (isinstance(w, float) and math.isnan(w)):
        return 1.0
    if w < 1.0:
        return 1.20
    if w < 2.5:
        return 1.05
    if w < 5.0:
        return 1.00
    return 0.95


def wind_class(w):
    if pd.isna(w):
        return "sin_dato"
    if w < 1.0:
        return "muy_baja"
    if w < 2.5:
        return "baja"
    if w < 5.0:
        return "moderada"
    return "alta"


def trapmf(x, a, b, c, d):
    return float(max(min((x - a) / (b - a + 1e-9), 1.0, (d - x) / (d - c + 1e-9)), 0.0))


def fuzzify_risk(r):
    mu_low = trapmf(r, 0.00, 0.00, 0.25, 0.45)
    mu_med = trapmf(r, 0.30, 0.45, 0.60, 0.75)
    mu_high = trapmf(r, 0.65, 0.80, 1.20, 9e9)
    mus = [mu_low, mu_med, mu_high]
    label = ["bajo", "medio", "alto"][int(np.argmax(mus))]
    return mu_low, mu_med, mu_high, label


def confidence_heuristic(row):
    present = sum(1 for k in THRESHOLDS if pd.notna(_safe_get(row, k)))
    base = present / len(THRESHOLDS)
    if pd.isna(_safe_get(row, "wind_ms", np.nan)):
        base *= 0.9
    return float(np.clip(base, 0.0, 1.0))


def score_row(row):
    # normaliza cada contaminante
    nv = {pol: _norm(_safe_get(row, pol), pol) for pol in THRESHOLDS}
    R = 0.0
    tw = 0.0
    for pol, w in WEIGHTS.items():
        v = nv.get(pol, np.nan)
        if pd.notna(v):
            R += w * v
            tw += w
    R = (R / tw) if tw > 0 else np.nan

    wms = _safe_get(row, "wind_ms", np.nan)
    mult = dispersion_multiplier(wms) if pd.notna(R) else 1.0
    Rp = R * mult if pd.notna(R) else np.nan

    if pd.isna(Rp):
        mu_l = mu_m = mu_h = np.nan
        label = "sin_datos"
    else:
        mu_l, mu_m, mu_h, label = fuzzify_risk(Rp)

    conf = confidence_heuristic(row)

    contrib = {}
    if tw > 0:
        for pol, w in WEIGHTS.items():
            v = nv.get(pol, np.nan)
            contrib[pol] = max(0.0, float((w * v) / (R * tw))) if (pd.notna(v) and R > 0) else 0.0

    return Rp, mu_l, mu_m, mu_h, label, conf, mult, contrib, nv


def score_batch(df):
    out = df.copy()
    for c in list(THRESHOLDS.keys()) + OPTIONAL_MET + ["station", "datetime"]:
        if c not in out.columns:
            out[c] = np.nan
    res = out.apply(score_row, axis=1, result_type="expand")
    out[
        [
            "risk_index",
            "fuzzy_low",
            "fuzzy_med",
            "fuzzy_high",
            "risk_label",
            "confidence",
            "disp_mult",
            "_contrib",
            "_norms",
        ]
    ] = res
    return out


def calibrate_prob(scores):
    x = np.clip(scores, 0, 1.2)
    k = 8.0
    x0 = 0.6
    return 1.0 / (1.0 + np.exp(-k * (x - x0)))


def who_compare(pol, val):
    key = {
        "PM25": "PM25_24h",
        "PM10": "PM10_24h",
        "SO2": "SO2_24h",
        "NO2": "NO2_24h",
        "O3": "O3_8h",
        "CO": "CO_24h",
    }.get(pol)
    if key is None or key not in WHO_GUIDE or pd.isna(val):
        return None
    thr = WHO_GUIDE[key]
    unit = "mg/m3" if pol == "CO" else "µg/m3"
    ratio = val / thr if thr > 0 else np.nan
    if pd.isna(ratio):
        return None
    tag = "excede" if ratio >= 1.0 else "≤"
    return f"{pol}: {val:.1f} {unit} ({tag} {ratio:.2f}× OMS)"


def rolling_slope(s, win=6):
    s = pd.to_numeric(s, errors="coerce")
    if len(s.dropna()) < 2:
        return np.nan
    if len(s) < win:
        win = len(s)
    y = s.iloc[-win:].values
    x = np.arange(len(y))
    denom = ((x - x.mean()) * (x - x.mean())).sum()
    if denom == 0:
        return 0.0
    return float(((x - x.mean()) * (y - y.mean())).sum() / denom)


def counterfactual_reduction(row, risk_th=0.6):
    r = _safe_get(row, "risk_index", np.nan)
    mult = _safe_get(row, "disp_mult", 1.0)
    contrib = row.get("_contrib", {})
    norms = row.get("_norms", {})
    if pd.isna(r) or r == 0 or not contrib:
        return None
    Rb = r / mult if mult != 0 else r
    dom = max(contrib.items(), key=lambda kv: kv[1])[0]
    w = WEIGHTS[dom]
    n_dom = norms.get(dom, np.nan)
    if pd.isna(n_dom) or w == 0:
        return None
    target = min(Rb, risk_th / mult)
    sumw = sum(WEIGHTS.values())
    other = Rb * sumw - w * n_dom
    n_needed = max(0.0, (target * sumw - other) / w)
    thr = THRESHOLDS[dom]
    curr = row[dom]
    tgt = n_needed * thr
    delta = (curr - tgt) if pd.notna(curr) else np.nan
    if pd.isna(delta):
        return None
    unit = "mg/m3" if dom == "CO" else "µg/m3"
    return {
        "dominante": dom,
        "actual": curr,
        "objetivo": max(0.0, tgt),
        "disminuir": max(0.0, delta),
        "unidad": unit,
    }


def wind_textual(w):
    if pd.isna(w):
        return "viento no reportado"
    if w < 1.0:
        return f"viento muy bajo ({w:.1f} m/s)"
    if w < 2.5:
        return f"viento bajo ({w:.1f} m/s)"
    if w < 5.0:
        return f"viento moderado ({w:.1f} m/s)"
    return f"viento alto ({w:.1f} m/s)"


def narrative_block(rows, who=False, risk_th=0.6) -> List[str]:
    """Devuelve la narrativa como lista de strings (para la API)."""
    out_lines: List[str] = []
    for row in rows:
        dt = row.get("datetime")
        dt_str = str(dt)[:19] if pd.notna(dt) else "<sin fecha>"
        st = row.get("station", "<sin_estación>")
        r = row.get("risk_index", np.nan)
        label = row.get("risk_label", "sin_datos")
        conf = row.get("confidence", np.nan)
        wms = row.get("wind_ms", np.nan)
        contrib = row.get("_contrib", {})
        top3 = sorted(contrib.items(), key=lambda kv: kv[1], reverse=True)[:3]
        top_str = "; ".join([f"{k}={v*100:.0f}%" for k, v in top3 if v > 0])

        who_lines = []
        if who:
            for pol in ["PM25", "PM10", "NO2", "SO2", "O3", "CO"]:
                v = row.get(pol, np.nan)
                t = who_compare(pol, v)
                if t:
                    who_lines.append(t)

        ctx = row.get("_context", {})
        s3 = ctx.get("slope3", np.nan)
        s6 = ctx.get("slope6", np.nan)
        s12 = ctx.get("slope12", np.nan)
        trend = f"slopes (3h={s3:+.2f}, 6h={s6:+.2f}, 12h={s12:+.2f})"
        p_ex = row.get("_p_ex", np.nan)
        cf = counterfactual_reduction(row, risk_th=risk_th)

        lines = []
        lines.append(f"[{st} | {dt_str}]")
        lines.append(f" Riesgo {label} | índice={r:.2f} | confianza={conf:.2f} | ventilación={wind_class(wms)} ({wind_textual(wms)})")
        if top_str:
            lines.append(f" Descomposición del índice (top-3): {top_str}")
        if who_lines:
            lines.append(" Comparación OMS: " + " | ".join(who_lines))
        lines.append(f" Tendencia local: {trend}")
        if not pd.isna(p_ex):
            lines.append(f" Prob. de excedencia (calibrada): {p_ex:.2f}")
        if cf:
            lines.append(
                f" Contrafactual: si {cf['dominante']} ↓ {cf['disminuir']:.1f} {cf['unidad']} (→ {cf['objetivo']:.1f} {cf['unidad']}), el índice caería ≤ {risk_th:.2f}"
            )
        if label == "alto":
            lines.append(" Recomendación: Exposición elevada; limitar actividad al aire libre; intensificar monitoreo; evaluar fuentes locales y ventilación.")
        elif label == "medio":
            lines.append(" Recomendación: Riesgo intermedio; precaución población sensible; vigilar evolución; gestionar fuentes en horas pico.")
        else:
            lines.append(" Recomendación: Condiciones aceptables; mantener vigilancia.")
        out_lines.append(" ".join(lines))
    return out_lines


def _normalize_datetime(df: pd.DataFrame) -> pd.DataFrame:
    cols_lower = {c.lower(): c for c in df.columns}
    if all(k in cols_lower for k in ["year", "month", "day", "hour"]):
        df["datetime"] = pd.to_datetime(
            dict(
                year=df[cols_lower["year"]],
                month=df[cols_lower["month"]],
                day=df[cols_lower["day"]],
                hour=df[cols_lower["hour"]],
            ),
            errors="coerce",
        )
    elif "datetime" in cols_lower:
        df["datetime"] = pd.to_datetime(df[cols_lower["datetime"]], errors="coerce")
    else:
        for cand in ["timestamp", "date", "fecha", "time"]:
            if cand in cols_lower:
                df["datetime"] = pd.to_datetime(df[cols_lower[cand]], errors="coerce")
                break
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"]).dt.floor("h")
    return df


def _normalize_station(df: pd.DataFrame) -> pd.DataFrame:
    if "station" not in df.columns:
        df["station"] = "<sin_estación>"
    df["station"] = df["station"].astype(str).str.strip().str.lower()
    return df


def compute_rh_if_possible(df: pd.DataFrame) -> pd.DataFrame:
    if "rh_pct" in df.columns and df["rh_pct"].notna().any():
        return df
    if "temp_C" not in df.columns or "dewpoint_C" not in df.columns:
        return df
    T = pd.to_numeric(df["temp_C"], errors="coerce")
    Td = pd.to_numeric(df["dewpoint_C"], errors="coerce")
    a, b = 17.62, 243.12
    es = 6.112 * np.exp((a * T) / (b + T))
    e = 6.112 * np.exp((a * Td) / (b + Td))
    RH = 100.0 * (e / es)
    df["rh_pct"] = RH.clip(0, 100)
    return df


def load_any_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = _normalize_datetime(df)
    rename_map = {}
    for k in df.columns:
        if k.strip().upper() == "PM2.5":
            rename_map[k] = "PM25"
    if "TEMP" in df.columns:
        rename_map["TEMP"] = "temp_C"
    if "WSPM" in df.columns:
        rename_map["WSPM"] = "wind_ms"
    if "PRES" in df.columns:
        rename_map["PRES"] = "pressure_hPa"
    if "DEWP" in df.columns:
        rename_map["DEWP"] = "dewpoint_C"
    if "RAIN" in df.columns:
        rename_map["RAIN"] = "rain_mm"
    if "wd" in df.columns:
        rename_map["wd"] = "wind_dir"
    df = df.rename(columns=rename_map)
    keep = [
        "datetime",
        "station",
        "PM25",
        "PM10",
        "SO2",
        "NO2",
        "O3",
        "CO",
        "wind_ms",
        "temp_C",
        "rh_pct",
        "pressure_hPa",
        "rain_mm",
        "dewpoint_C",
        "wind_dir",
    ]
    for c in keep:
        if c not in df.columns:
            df[c] = np.nan
    df = df[keep]
    try:
        co_med = pd.to_numeric(df["CO"], errors="coerce").median()
        if pd.notna(co_med) and co_med > 50:
            df["CO"] = pd.to_numeric(df["CO"], errors="coerce") / 1000.0
            print("⚠ Nota: CO parecía en µg/m³; se convirtió automáticamente a mg/m³ (÷1000).")
    except Exception:
        pass
    df = compute_rh_if_possible(df)
    df = _normalize_station(df)
    return df


def load_predictions_global(pred_global_path: str) -> pd.DataFrame:
    g = pd.read_csv(pred_global_path)
    g = _normalize_datetime(g)
    g = _normalize_station(g)
    out = pd.DataFrame({"datetime": g["datetime"], "station": g["station"]})
    for pol, predc in PRED_COLS.items():
        if predc in g.columns:
            out[pol] = g[predc]
        elif pol in g.columns:
            out[pol] = g[pol]
        else:
            out[pol] = np.nan
    for m in OPTIONAL_MET:
        out[m] = g[m] if m in g.columns else np.nan
    return out


def merge_observed_meteo(base: pd.DataFrame, observed: pd.DataFrame, overwrite: bool = False) -> pd.DataFrame:
    b = base.copy()
    o = observed.copy()
    b = _normalize_datetime(b)
    o = _normalize_datetime(o)
    b = _normalize_station(b)
    o = _normalize_station(o)
    keys = ["station", "datetime"]
    met_cols = OPTIONAL_MET
    o = o[["station", "datetime"] + met_cols]
    before = b[met_cols].notna().sum().sum()
    merged = b.merge(o, on=keys, how="left", suffixes=("", "_obs"))
    filled_counts = {}
    for m in met_cols:
        src = f"{m}_obs"
        if src not in merged.columns:
            continue
        if overwrite:
            new_col = merged[src].where(merged[src].notna(), merged[m])
        else:
            new_col = merged[m].where(merged[m].notna(), merged[src])
        filled_counts[m] = int((merged[m].isna() & new_col.notna()).sum())
        merged[m] = new_col
        merged.drop(columns=[src], inplace=True)
    after = merged[met_cols].notna().sum().sum()
    gained = after - before
    print(
        "Cobertura MET añadida: +%d celdas rellenadas. Por variable: %s"
        % (gained, ", ".join([f"{k}:+{v}" for k, v in filled_counts.items()]))
    )
    return merged


def enrich_context(df: pd.DataFrame, risk_th: float = 0.6) -> pd.DataFrame:
    df["_p_ex"] = calibrate_prob(df["risk_index"].fillna(0.0).values)
    if "datetime" in df.columns:
        df = df.sort_values(["station", "datetime"]).reset_index(drop=True)
    else:
        df = df.sort_values(["station"]).reset_index(drop=True)
    ctx = []
    for st, g in df.groupby(df["station"].astype(str)):
        g = g.reset_index()
        orig_idx = g["index"].values
        pm = pd.to_numeric(g["PM25"], errors="coerce")
        for i in range(len(g)):
            loc = {
                "slope3": rolling_slope(pm.iloc[: i + 1], 3),
                "slope6": rolling_slope(pm.iloc[: i + 1], 6),
                "slope12": rolling_slope(pm.iloc[: i + 1], 12),
            }
            ctx.append((orig_idx[i], loc))
    cmap = dict(ctx)
    df["_context"] = df.index.map(lambda i: cmap.get(i, {}))
    return df


def select_rows(df: pd.DataFrame, topk: int, station_filter: Optional[str]) -> pd.DataFrame:
    sub = df
    if station_filter:
        sub = sub[sub["station"].astype(str).str.contains(station_filter, case=False, na=False)].copy()
    if topk and topk > 0:
        sub = sub.sort_values("risk_index", ascending=False).head(topk).copy()
    return sub


# ------------------------ helpers para la API ------------------------
def make_importances_from_weights() -> List[Dict[str, float]]:
    """Devuelve importancias fake usando los pesos del índice."""
    return [{"feature": k, "importance": float(v)} for k, v in WEIGHTS.items()]
