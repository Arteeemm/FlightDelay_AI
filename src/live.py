"""Живое табло FlightDelay AI: реальные рейсы -> входы модели v2 -> прогноз задержки.

Источники:
  * AeroDataBox (RapidAPI), FIDS аэропорта: вылеты и прилёты с плановым и фактическим
    (revised) временем и регистрацией самолёта. Один запрос = 2 API-единицы, окно ≤ 12 ч.
    Ключ: переменная окружения AERODATABOX_KEY или строка AERODATABOX_KEY=... в файле .env
  * aviationweather.gov: METAR за последние часы (бесплатно, без ключа).

Признаки строятся ТАК ЖЕ, как в датасете v2 (build_dataset_v2.py), но из живых данных:
  * почасовое окно: 3 последних ЗАВЕРШИВШИХСЯ часа до текущего момента (погода + загруженность);
  * момент прогноза cutoff = сейчас, горизонт = время до планового вылета (1–6 ч);
  * предыдущий рейс борта — прилёт этого же самолёта в наш аэропорт (по регистрации).

Ограничение: модель обучена на 15 аэропортах США и американских авиакомпаниях из BTS,
поэтому табло фильтруется так же: внутренние рейсы, без кодшеринга и грузовых.
"""
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from pandas.tseries.holiday import USFederalHolidayCalendar

sys.path.insert(0, str(Path(__file__).parent))
from config import AIRPORTS, DATA_DIR, DELAY_THRESHOLD, ROOT  # noqa: E402
from build_dataset import COVER, WEATHER_FEATURES, TRAFFIC_FEATURES  # noqa: E402

ADB_HOST = "aerodatabox.p.rapidapi.com"
METAR_URL = "https://aviationweather.gov/api/data/metar"
CACHE_DIR = DATA_DIR / "live_cache"
FIDS_MAX_AGE_MIN = 10       # не чаще одного платного запроса табло на аэропорт за 10 минут
PAST_H, FUTURE_H = 6, 6     # окно запроса: 6 ч назад (история) + 6 ч вперёд (прогноз) = 12 ч
STEPS = 3
DEPARTED = {"Departed", "EnRoute", "Approaching", "Arrived"}
CANCELLED = {"Canceled", "CanceledUncertain"}
US_COUNTRIES = {"US", "PR", "VI", "GU", "AS", "MP"}


class LiveError(RuntimeError):
    pass


# ============================================================================ источники
def api_key():
    key = os.environ.get("AERODATABOX_KEY")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("AERODATABOX_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    return key


def _cache(name):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / name


def fetch_fids(iata, now_local, force=False):
    """Табло аэропорта за [сейчас − 6 ч, сейчас + 6 ч]. Кэш на FIDS_MAX_AGE_MIN минут."""
    path = _cache(f"fids_{iata}.json")
    if path.exists() and not force:
        c = json.loads(path.read_text(encoding="utf-8"))
        age = (time.time() - c["fetched_at"]) / 60
        if age < FIDS_MAX_AGE_MIN:
            return c["data"], c["fetched_at"]
    key = api_key()
    if not key:
        raise LiveError("Нет ключа AeroDataBox: добавьте строку AERODATABOX_KEY=... в файл .env")
    frm = (now_local - pd.Timedelta(hours=PAST_H)).strftime("%Y-%m-%dT%H:%M")
    to = (now_local + pd.Timedelta(hours=FUTURE_H)).strftime("%Y-%m-%dT%H:%M")
    r = requests.get(
        f"https://{ADB_HOST}/flights/airports/iata/{iata}/{frm}/{to}",
        headers={"X-RapidAPI-Key": key, "X-RapidAPI-Host": ADB_HOST},
        params={"withLeg": "true", "direction": "Both", "withCancelled": "true",
                "withCodeshared": "false", "withCargo": "false", "withPrivate": "false",
                "withLocation": "false"},
        timeout=60)
    if r.status_code == 204:
        data = {"departures": [], "arrivals": []}
    elif r.status_code in (401, 403):
        raise LiveError(f"AeroDataBox отклонил ключ ({r.status_code}). Проверьте подписку на RapidAPI.")
    elif r.status_code == 429:
        raise LiveError("Превышен лимит запросов AeroDataBox (429). Подождите или смените тариф.")
    else:
        r.raise_for_status()
        data = r.json()
    fetched = time.time()
    path.write_text(json.dumps({"fetched_at": fetched, "data": data}, ensure_ascii=False), encoding="utf-8")
    return data, fetched


def fetch_metar(iata, hours=8):
    path = _cache(f"metar_{iata}.json")
    if path.exists() and time.time() - path.stat().st_mtime < 600:
        return json.loads(path.read_text(encoding="utf-8"))
    r = requests.get(METAR_URL, params={"ids": "K" + iata, "format": "json", "hours": hours}, timeout=60)
    r.raise_for_status()
    data = r.json() if r.text.strip() else []
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def cached_snapshot(iata):
    """Последний сохранённый ответ табло и METAR: (data, fetched_at, metar) или None."""
    fp, mp = _cache(f"fids_{iata}.json"), _cache(f"metar_{iata}.json")
    if not fp.exists():
        return None
    c = json.loads(fp.read_text(encoding="utf-8"))
    metar = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else []
    return c["data"], c["fetched_at"], metar


def cached_airports():
    return sorted(p.stem.split("_", 1)[1] for p in CACHE_DIR.glob("fids_*.json"))


# ============================================================================ разбор
def _t(d, kind="local"):
    """DateTimeContract -> наивное время (local — местное время аэропорта, utc — UTC)."""
    if not d or not d.get(kind):
        return pd.NaT
    ts = pd.Timestamp(d[kind].replace("Z", "+00:00"))
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None) if kind == "utc" else ts.tz_localize(None)
    return ts


def _side(item, key):
    return item.get(key) or {}


def parse_fids(data, iata, carriers):
    """FIDS -> две таблицы (вылеты и прилёты) в терминах, близких к BTS."""
    rows = {"dep": [], "arr": []}
    for kind, items in (("dep", data.get("departures") or []), ("arr", data.get("arrivals") or [])):
        for it in items:
            airline = (it.get("airline") or {}).get("iata")
            if it.get("isCargo") or it.get("codeshareStatus") == "IsCodeshared" or airline not in carriers:
                continue
            dep, arr = _side(it, "departure"), _side(it, "arrival")
            here, far = (dep, arr) if kind == "dep" else (arr, dep)
            far_ap = far.get("airport") or {}
            country = str(far_ap.get("countryCode") or "").upper()   # API отдаёт "us" строчными
            if country and country not in US_COUNTRIES:
                continue                      # BTS — только внутренние рейсы
            status = it.get("status", "Unknown")
            here_rev = _t(here.get("revisedTime")) if here.get("revisedTime") else _t(here.get("runwayTime"))
            rows[kind].append({
                "number": it.get("number", ""), "carrier": airline, "status": status,
                "reg": ((it.get("aircraft") or {}).get("reg") or "").replace("-", "").upper(),
                "model": (it.get("aircraft") or {}).get("model"),
                "far": far_ap.get("iata"), "far_name": far_ap.get("municipalityName") or far_ap.get("name"),
                "far_lat": (far_ap.get("location") or {}).get("lat"),
                "far_lon": (far_ap.get("location") or {}).get("lon"),
                "sched": _t(here.get("scheduledTime")),          # местное время нашего аэропорта
                "revised": here_rev,
                "sched_utc": _t(here.get("scheduledTime"), "utc"),
                "far_sched_utc": _t(far.get("scheduledTime"), "utc"),
                "far_sched_local": _t(far.get("scheduledTime")),
                "far_revised_utc": _t(far.get("revisedTime"), "utc") if far.get("revisedTime")
                else _t(far.get("runwayTime"), "utc"),
                "terminal": here.get("terminal"), "gate": here.get("gate"),
            })
    dep = pd.DataFrame(rows["dep"])
    arr = pd.DataFrame(rows["arr"])
    for df in (dep, arr):
        if len(df):
            df.drop_duplicates(subset=["number", "sched"], inplace=True)
    return dep, arr


def parse_metar(obs, tz):
    """aviationweather JSON -> DataFrame с колонками, совместимыми с WEATHER_FEATURES."""
    rows = []
    for o in obs:
        t = pd.Timestamp(o["obsTime"], unit="s", tz="UTC").tz_convert(tz).tz_localize(None)
        tc, dc = o.get("temp"), o.get("dewp")
        rh = (100 * math.exp(17.625 * dc / (243.04 + dc)) / math.exp(17.625 * tc / (243.04 + tc))
              if tc is not None and dc is not None else np.nan)
        wdir = o.get("wdir")
        wdir = float(wdir) if isinstance(wdir, (int, float)) else 0.0     # "VRB" -> 0
        wspd = float(o.get("wspd") or 0)
        gust = o.get("wgst")
        vis = o.get("visib")
        vis = 10.0 if vis is None or (isinstance(vis, str) and "+" in vis) else min(float(vis), 10.0)
        ceil, cover = 12000.0, 0
        for c in o.get("clouds") or []:
            cv = str(c.get("cover", "")).replace("OVX", "VV")
            cover = max(cover, COVER.get(cv, 0))
            if cv in ("BKN", "OVC", "VV") and c.get("base") is not None:
                ceil = min(ceil, float(c["base"]))
        m = re.search(r"\sP(\d{4})(\s|$)", o.get("rawOb", ""))
        wx = o.get("wxString") or ""
        rows.append({
            "t": t, "temp_f": tc * 9 / 5 + 32 if tc is not None else np.nan,
            "dewpoint_f": dc * 9 / 5 + 32 if dc is not None else np.nan, "rel_humidity": rh,
            "wind_kt": wspd, "wind_u": wspd * math.sin(math.radians(wdir)),
            "wind_v": wspd * math.cos(math.radians(wdir)),
            "gust_excess_kt": max(float(gust) - wspd, 0) if gust else 0.0, "visibility_mi": vis,
            "altimeter_inhg": float(o["altim"]) * 0.02953 if o.get("altim") else np.nan,
            "precip_in": int(m.group(1)) / 100 if m else 0.0,
            "ceiling_kft": min(ceil, 12000) / 1000, "cloud_cover": cover,
            "wx_rain": float(bool(re.search(r"RA|DZ", wx))),
            "wx_snow": float(bool(re.search(r"SN|SG|PL|GS|IC", wx))),
            "wx_fog_mist": float(bool(re.search(r"FG|BR|HZ", wx))),
            "wx_thunder": float(bool(re.search(r"TS", wx))),
            "wx_freezing": float(bool(re.search(r"FZ", wx))),
        })
    return pd.DataFrame(rows).sort_values("t") if rows else pd.DataFrame(columns=["t"] + WEATHER_FEATURES)


# ============================================================================ признаки
def _hour_cells(now_local):
    """Начала трёх последних завершившихся часов (по возрастанию)."""
    h0 = now_local.floor("h")
    return [h0 - pd.Timedelta(hours=k) for k in range(STEPS, 0, -1)]


def weather_window(metar, cells):
    out = np.zeros((STEPS, len(WEATHER_FEATURES)), np.float32)
    last = None
    for i, hs in enumerate(cells):
        inside = metar[(metar["t"] >= hs) & (metar["t"] < hs + pd.Timedelta(hours=1))] if len(metar) else metar
        stale = 0.0
        if len(inside):
            last = inside.iloc[-1]
        else:
            before = metar[metar["t"] < hs + pd.Timedelta(hours=1)] if len(metar) else metar
            last = before.iloc[-1] if len(before) else last
            stale = 1.0
        if last is None:
            raise LiveError("Нет METAR-наблюдений за последние часы")
        out[i] = [last[f] if f != "wx_stale" else stale for f in WEATHER_FEATURES]
    return np.nan_to_num(out)


def traffic_window(dep, arr, cells, now_local):
    """Почасовая загруженность нашего аэропорта — как TRAFFIC_FEATURES в датасете."""
    out = np.zeros((STEPS, len(TRAFFIC_FEATURES)), np.float32)
    d = dep.copy()
    a = arr.copy()
    d["departed"] = d["status"].isin(DEPARTED) & d["revised"].notna() & (d["revised"] <= now_local)
    a["arrived"] = (a["status"] == "Arrived") & a["revised"].notna() & (a["revised"] <= now_local)
    d["delay"] = (d["revised"] - d["sched"]).dt.total_seconds() / 60
    a["delay"] = (a["revised"] - a["sched"]).dt.total_seconds() / 60
    # «вылет» для очереди: фактический, иначе (ещё не улетел / отменён) — плановый + 6 ч, как в датасете
    end = d["revised"].where(d["departed"], d["sched"] + pd.Timedelta(hours=6))
    for i, hs in enumerate(cells):
        he = hs + pd.Timedelta(hours=1)
        ds = d[d["departed"] & (d["revised"] >= hs) & (d["revised"] < he)]
        ar = a[a["arrived"] & (a["revised"] >= hs) & (a["revised"] < he)]
        out[i] = [
            ((d["sched"] >= hs) & (d["sched"] < he)).sum(),
            ((a["sched"] >= hs) & (a["sched"] < he)).sum(),
            len(ds), (ds["delay"] >= DELAY_THRESHOLD).sum(), ds["delay"].mean() if len(ds) else 0,
            len(ar), ar["delay"].mean() if len(ar) else 0,
            ((d["sched"].dt.floor("h") <= hs) & (end.dt.floor("h") > hs)).sum(),
        ]
    return out


def _haversine_mi(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 3958.8 * 2 * math.asin(math.sqrt(h))


AIRPORT_COORDS = {  # для расчёта дистанции, если в ответе API нет координат нашего аэропорта
    "ATL": (33.6367, -84.4281), "DFW": (32.8968, -97.0380), "DEN": (39.8617, -104.6731),
    "ORD": (41.9786, -87.9048), "LAX": (33.9425, -118.4081), "CLT": (35.2140, -80.9431),
    "LAS": (36.0801, -115.1522), "PHX": (33.4343, -112.0116), "MCO": (28.4294, -81.3090),
    "SEA": (47.4490, -122.3093), "JFK": (40.6398, -73.7789), "EWR": (40.6925, -74.1687),
    "SFO": (37.6190, -122.3749), "BOS": (42.3643, -71.0052), "LGA": (40.7772, -73.8726),
}


def build_live_inputs(iata, dep, arr, metar, now_local, tables):
    """-> (таблица рейсов на табло с признаками, сырое окно (N, 3, F)) для рейсов через 0–6 ч."""
    cells = _hour_cells(now_local)
    window = np.concatenate([weather_window(metar, cells), traffic_window(dep, arr, cells, now_local)], axis=1)

    up = dep[(dep["sched"] > now_local) & (dep["sched"] <= now_local + pd.Timedelta(hours=FUTURE_H))
             & ~dep["status"].isin(DEPARTED | CANCELLED)].copy()
    if up.empty:
        return up, np.zeros((0, STEPS, window.shape[1]), np.float32)
    now_utc = pd.Timestamp(now_local.tz_localize(AIRPORTS[iata]).tz_convert("UTC").tz_localize(None))
    hol = USFederalHolidayCalendar().holidays(now_local - pd.Timedelta(days=40),
                                              now_local + pd.Timedelta(days=40)).to_numpy()
    lat0, lon0 = AIRPORT_COORDS[iata]

    mins_to_dep = (up["sched"] - now_local).dt.total_seconds() / 60
    up["horizon_h"] = np.clip(mins_to_dep / 60, 1, 6)       # модель обучена на 1–6 ч
    up["horizon_true_min"] = mins_to_dep
    up["cutoff_min_in_hour"] = float(now_local.minute)
    hour = up["sched"].dt.hour + up["sched"].dt.minute / 60
    up["dep_hour_sin"] = np.sin(2 * np.pi * hour / 24)
    up["dep_hour_cos"] = np.cos(2 * np.pi * hour / 24)
    dn = up["sched"].dt.normalize().to_numpy()
    up["days_to_holiday"] = np.minimum(np.min(np.abs(dn[:, None] - hol[None, :]), axis=1)
                                       / np.timedelta64(1, "D"), 14)

    def distance(r):
        if pd.notna(r["far_lat"]) and pd.notna(r["far_lon"]):
            return _haversine_mi(lat0, lon0, r["far_lat"], r["far_lon"])
        return tables["route_distance"].get(f"{iata}_{r['far']}", 1000.0)

    up["distance"] = up.apply(distance, axis=1)
    elapsed = (up["far_sched_utc"] - up["sched_utc"]).dt.total_seconds() / 60
    up["crs_elapsed"] = elapsed.where(elapsed > 0, up["distance"] / 8 + 30)
    sched_hour = dep["sched"].dt.floor("h")
    up["origin_sched_dep_same_hour"] = up["sched"].dt.floor("h").map(sched_hour.value_counts()).fillna(0)

    prof = tables["dest_arr_profile"]

    def dest_load(r):
        if r["far"] not in prof or pd.isna(r["far_sched_local"]):
            return -1.0
        t = r["far_sched_local"]
        return prof[r["far"]].get(f"{t.dayofweek + 1}_{t.hour}", 0.0)

    up["dest_sched_arr_same_hour"] = up.apply(dest_load, axis=1)

    # --- предыдущий рейс самолёта: его прилёт в наш аэропорт (по регистрации)
    arr_reg = arr[arr["reg"].str.len() > 2] if len(arr) else arr
    feats = []
    for _, r in up.iterrows():
        tail_known = bool(r["reg"]) and len(r["reg"]) > 2
        f = dict(has_prev_leg=0.0, prev_sched_turn_min=0.0, prev_dep_known=0.0, prev_dep_delay=0.0,
                 prev_arr_known=0.0, prev_arr_delay=0.0, prev_pending_min=0.0,
                 tail_known=float(tail_known),
                 prev_info="борт ещё не назначен" if not tail_known else "первый рейс борта в окне табло")
        if tail_known and len(arr_reg):
            c = arr_reg[(arr_reg["reg"] == r["reg"]) & (arr_reg["sched"] < r["sched"])]
            c = c[(r["sched_utc"] - c["far_sched_utc"]) < pd.Timedelta(hours=18)]
            if len(c):
                p = c.sort_values("sched").iloc[-1]
                f["has_prev_leg"] = 1.0
                f["prev_sched_turn_min"] = float(np.clip((r["sched"] - p["sched"]).total_seconds() / 60,
                                                         -60, 18 * 60))
                # статус в табло относится к НАШЕМУ аэропорту («Expected» = ещё не прилетел),
                # поэтому вылет предыдущего рейса определяем по времени: фактический вылет в прошлом
                dep_known = pd.notna(p["far_revised_utc"]) and p["far_revised_utc"] < now_utc
                arr_known = p["status"] == "Arrived" and pd.notna(p["revised"]) and p["revised"] < now_local
                if dep_known:
                    f["prev_dep_known"] = 1.0
                    f["prev_dep_delay"] = (p["far_revised_utc"] - p["far_sched_utc"]).total_seconds() / 60
                if arr_known:
                    f["prev_arr_known"] = 1.0
                    f["prev_arr_delay"] = (p["revised"] - p["sched"]).total_seconds() / 60
                if not dep_known and pd.notna(p["far_sched_utc"]) and p["far_sched_utc"] < now_utc:
                    f["prev_pending_min"] = (now_utc - p["far_sched_utc"]).total_seconds() / 60
                f["prev_info"] = (f"{p['number']} из {p['far']}: "
                                  + ("уже прилетел" if arr_known else
                                     "в пути" if dep_known else
                                     f"ещё не вылетел (опаздывает на {f['prev_pending_min']:.0f} мин)"
                                     if f["prev_pending_min"] > 0 else "вылет по расписанию позже"))
        feats.append(f)
    up = pd.concat([up.reset_index(drop=True), pd.DataFrame(feats)], axis=1)

    # --- авиакомпания в аэропорту за 3 завершившихся часа
    d = dep[dep["status"].isin(DEPARTED) & dep["revised"].notna()
            & (dep["revised"] >= cells[0]) & (dep["revised"] < cells[-1] + pd.Timedelta(hours=1))].copy()
    d["delay"] = (d["revised"] - d["sched"]).dt.total_seconds() / 60
    g = d.groupby("carrier")["delay"].agg(n="size", share=lambda x: (x >= DELAY_THRESHOLD).mean(), mean="mean")
    up["carrier_dep_cnt_3h"] = up["carrier"].map(g["n"]).fillna(0)
    up["carrier_del15_share_3h"] = up["carrier"].map(g["share"]).fillna(0)
    up["carrier_delay_mean_3h"] = up["carrier"].map(g["mean"]).fillna(0)

    # --- категориальные (как в датасете)
    up["origin"] = iata
    up["dest"] = up["far"].fillna("")
    up["day_of_week"] = up["sched"].dt.dayofweek + 1
    up["month"] = up["sched"].dt.month
    up["dep_hour"] = up["sched"].dt.hour
    up["sched_dep"] = up["sched"]
    raw = np.repeat(window[None], len(up), axis=0).astype(np.float32)
    return up, raw


class LiveBoard:
    """Живое табло одного аэропорта с прогнозами модели v2."""

    def __init__(self, models_dir=ROOT / "models_v2", processed_dir=DATA_DIR / "processed_v2"):
        from features import Preprocessor
        self.models_dir = Path(models_dir)
        self.prep = Preprocessor.load(self.models_dir / "preprocessor.json")
        self.carriers = set(self.prep.state["vocab"]["carrier"])
        tpath = Path(processed_dir) / "live_tables.json"
        self.tables = (json.loads(tpath.read_text(encoding="utf-8")) if tpath.exists()
                       else {"dest_arr_profile": {}, "route_distance": {}})
        self._models = {}

    def available_models(self):
        order = ["ensemble", "gru", "lstm", "cnn_lstm", "dense"]
        found = [p.parent.name for p in self.models_dir.glob("*/model.keras")]
        members = self.model_metrics("ensemble").get("members", [])
        if members and all(m in found for m in members):
            found.append("ensemble")
        return sorted(found, key=lambda n: order.index(n) if n in order else 99)

    def model_metrics(self, name):
        p = self.models_dir / name / "metrics.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def model(self, name):
        if name not in self._models:
            from tensorflow import keras
            self._models[name] = keras.models.load_model(self.models_dir / name / "model.keras", compile=False)
        return self._models[name]

    def predict(self, name, df, raw):
        members = self.model_metrics(name).get("members") if name == "ensemble" else None
        if members:  # ансамбль = среднее вероятностей и минут моделей-участников (как в train_v2.ensemble)
            outs = [self.predict(m, df, raw) for m in members]
            return np.mean([o[0] for o in outs], axis=0), np.mean([o[1] for o in outs], axis=0)
        X = {"seq": self.prep.transform_grid(raw), "num": self.prep.transform_static(df)}
        X.update(self.prep.encode_cats(df))
        p, r = (np.asarray(t) for t in self.model(name)(X, training=False))
        from features import reg_to_minutes
        return p.ravel(), reg_to_minutes(r.ravel())

    def board(self, iata, model_name, force=False, now_local=None, offline=False):
        """offline=True — табло из последнего сохранённого ответа (без запросов к API),
        «сейчас» = момент, когда этот ответ был получен."""
        tz = ZoneInfo(AIRPORTS[iata])
        if offline:
            c = cached_snapshot(iata)
            if c is None:
                raise LiveError(f"Для {iata} нет сохранённого табло — нужен хотя бы один запрос с интернетом.")
            data, fetched, metar_raw = c
            now_local = pd.Timestamp(datetime.fromtimestamp(fetched, tz).replace(tzinfo=None))
        else:
            now_local = now_local or pd.Timestamp(datetime.now(timezone.utc).astimezone(tz).replace(tzinfo=None))
            data, fetched = fetch_fids(iata, now_local, force=force)
            metar_raw = fetch_metar(iata)
        dep, arr = parse_fids(data, iata, self.carriers)
        metar = parse_metar(metar_raw, AIRPORTS[iata])
        up, raw = build_live_inputs(iata, dep, arr, metar, now_local, self.tables)
        info = {"now_local": now_local, "offline": offline, "fetched_at": datetime.fromtimestamp(fetched, tz).replace(tzinfo=None),
                "n_dep_raw": len(data.get("departures") or []), "n_dep": len(dep), "n_arr": len(arr),
                "window": raw[0] if len(raw) else None, "cells": _hour_cells(now_local)}
        if len(up):
            up["prob"], up["pred_min"] = self.predict(model_name, up, raw)
        return up, info
