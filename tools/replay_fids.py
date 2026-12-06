"""Режим воспроизведения: ответ «как от AeroDataBox FIDS», собранный из исторических данных BTS.

Нужен, чтобы проверить src/live.py без платных запросов и сверить признаки живого режима
с признаками датасета v2 для того же рейса и того же момента прогноза.

    from replay_fids import make_fids
    data = make_fids(bts_df, "ATL", pd.Timestamp("2026-03-14 15:20"))
"""
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import AIRPORTS  # noqa: E402


def _dt(local, tz):
    if pd.isna(local):
        return None
    utc = pd.Timestamp(local).tz_localize(tz, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")
    return {"local": pd.Timestamp(local).strftime("%Y-%m-%d %H:%M") + utc.tz_convert(tz).strftime("%z"),
            "utc": utc.strftime("%Y-%m-%d %H:%MZ")}


def make_fids(bts, iata, now_local, past_h=6, future_h=6):
    """bts: строки BTS с колонками sched_dep, sched_arr, actual_dep, actual_arr (как в build_dataset)."""
    tz = AIRPORTS[iata]
    lo, hi = now_local - pd.Timedelta(hours=past_h), now_local + pd.Timedelta(hours=future_h)
    block = pd.to_timedelta(bts["CRSElapsedTime"].fillna(bts["Distance"] / 8 + 30), unit="m")
    out = {"departures": [], "arrivals": []}

    def status(departed_at, arrived_at, cancelled):
        if cancelled:
            return "Canceled"
        if pd.notna(arrived_at) and arrived_at <= now_local:
            return "Arrived"
        if pd.notna(departed_at) and departed_at <= now_local:
            return "Departed"
        return "Expected"

    # вылеты из нашего аэропорта: наше время = местное время вылета
    d = bts[(bts["Origin"].astype(str) == iata) & (bts["sched_dep"] >= lo) & (bts["sched_dep"] < hi)]
    for _, r in d.iterrows():
        dep_utc = _dt(r["sched_dep"], tz)
        arr_utc = pd.Timestamp(dep_utc["utc"].replace("Z", "")) + block[r.name]
        st = status(r["actual_dep"], None, r["Cancelled"] == 1)
        out["departures"].append({
            "number": f"{r['Reporting_Airline']} {r['Flight_Number_Reporting_Airline']}", "status": st,
            "codeshareStatus": "IsOperator", "isCargo": False,
            "aircraft": {"reg": str(r["Tail_Number"]) if pd.notna(r["Tail_Number"]) else None},
            "airline": {"name": str(r["Reporting_Airline"]), "iata": str(r["Reporting_Airline"])},
            "departure": {"airport": {"iata": iata, "countryCode": "US"}, "quality": ["Basic"],
                          "scheduledTime": dep_utc,
                          **({"revisedTime": _dt(r["actual_dep"], tz)} if st != "Expected" and st != "Canceled" else {})},
            "arrival": {"airport": {"iata": str(r["Dest"]), "countryCode": "US"}, "quality": ["Basic"],
                        "scheduledTime": {"utc": arr_utc.strftime("%Y-%m-%d %H:%MZ"),
                                          "local": r["sched_arr"].strftime("%Y-%m-%d %H:%M")}},
        })
    # прилёты в наш аэропорт: наше время = местное время прилёта; вылет — через время в пути
    a = bts[(bts["Dest"].astype(str) == iata) & (bts["sched_arr"] >= lo - pd.Timedelta(hours=12))
            & (bts["sched_arr"] < hi)]
    for _, r in a.iterrows():
        arr_dt = _dt(r["sched_arr"], tz)
        arr_utc = pd.Timestamp(arr_dt["utc"].replace("Z", ""))
        dep_utc = arr_utc - block[r.name]
        act_dep_here = r["sched_arr"] - block[r.name] + pd.Timedelta(minutes=float(r["DepDelay"] or 0)) \
            if pd.notna(r["DepDelay"]) else pd.NaT
        st = status(act_dep_here, r["actual_arr"], r["Cancelled"] == 1)
        dep_side = {"airport": {"iata": str(r["Origin"]), "countryCode": "US"}, "quality": ["Basic"],
                    "scheduledTime": {"utc": dep_utc.strftime("%Y-%m-%d %H:%MZ")}}
        if st in ("Departed", "Arrived") and pd.notna(r["DepDelay"]):
            dep_side["revisedTime"] = {"utc": (dep_utc + pd.Timedelta(minutes=float(r["DepDelay"])))
                                       .strftime("%Y-%m-%d %H:%MZ")}
        arr_side = {"airport": {"iata": iata, "countryCode": "US"}, "quality": ["Basic"], "scheduledTime": arr_dt}
        if st == "Arrived":
            arr_side["revisedTime"] = _dt(r["actual_arr"], tz)
        out["arrivals"].append({
            "number": f"{r['Reporting_Airline']} {r['Flight_Number_Reporting_Airline']}", "status": st,
            "codeshareStatus": "IsOperator", "isCargo": False,
            "aircraft": {"reg": str(r["Tail_Number"]) if pd.notna(r["Tail_Number"]) else None},
            "airline": {"name": str(r["Reporting_Airline"]), "iata": str(r["Reporting_Airline"])},
            "departure": dep_side, "arrival": arr_side})
    return out


def iem_to_metar_json(iem_df, now_local, tz, hours=8):
    """Строки IEM (колонки tmpf, dwpf, …, valid в UTC) -> список в формате aviationweather JSON."""
    w = iem_df.copy()
    w["valid"] = pd.to_datetime(w["valid"])
    now_utc = pd.Timestamp(now_local).tz_localize(ZoneInfo(tz)).tz_convert("UTC").tz_localize(None)
    w = w[(w["valid"] <= now_utc) & (w["valid"] > now_utc - pd.Timedelta(hours=hours))]
    res = []
    for _, r in w.iterrows():
        num = lambda c: pd.to_numeric(r[c], errors="coerce")  # noqa: E731
        clouds = []
        for i in (1, 2, 3):
            c = r.get(f"skyc{i}")
            if isinstance(c, str) and c.strip():
                base = num(f"skyl{i}")
                clouds.append({"cover": c.strip(), "base": None if np.isnan(base) else float(base)})
        p = num("p01i")
        res.append({
            "obsTime": int(r["valid"].tz_localize("UTC").timestamp()),
            "temp": (num("tmpf") - 32) * 5 / 9 if not np.isnan(num("tmpf")) else None,
            "dewp": (num("dwpf") - 32) * 5 / 9 if not np.isnan(num("dwpf")) else None,
            "wdir": None if np.isnan(num("drct")) else float(num("drct")),
            "wspd": None if np.isnan(num("sknt")) else float(num("sknt")),
            "wgst": None if np.isnan(num("gust")) else float(num("gust")),
            "visib": None if np.isnan(num("vsby")) else float(num("vsby")),
            "altim": float(num("alti")) / 0.02953 if not np.isnan(num("alti")) else None,
            "wxString": r.get("wxcodes") if isinstance(r.get("wxcodes"), str) else "",
            "clouds": clouds,
            "rawOb": f"RMK P{int(round(p * 100)):04d}" if not np.isnan(p) and p > 0 else "",
        })
    return res
